// Optional Python binding for one independent workload replay on one CUDA
// context.
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <cupti_profiler_target.h>
#include <cupti_sass_metrics.h>
#include <cupti_target.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace py = pybind11;
namespace fs = std::filesystem;

namespace {
void check(CUptiResult status, const char *operation) {
  if (status != CUPTI_SUCCESS) {
    const char *description = nullptr;
    cuptiGetResultString(status, &description);
    throw std::runtime_error(
        std::string(operation) + ": " +
        (description ? description : std::to_string(status)));
  }
}

struct Replay {
  CUcontext context;
  uint32_t device;
  fs::path directory;
  CUpti_SubscriberHandle subscriber = nullptr;
  bool initialized = false;
  bool configured = false;
  bool enabled = false;
  std::mutex files;

  ~Replay() {
    if (enabled) {
      CUpti_SassMetricsDisable_Params p{
          CUpti_SassMetricsDisable_Params_STRUCT_SIZE};
      p.ctx = context;
      cuptiSassMetricsDisable(&p);
    }
    if (configured) {
      CUpti_SassMetricsUnsetConfig_Params p{
          CUpti_SassMetricsUnsetConfig_Params_STRUCT_SIZE};
      p.deviceIndex = device;
      cuptiSassMetricsUnsetConfig(&p);
    }
    if (subscriber)
      cuptiUnsubscribe(subscriber);
    if (initialized) {
      CUpti_Profiler_DeInitialize_Params end{
          CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
      cuptiProfilerDeInitialize(&end);
    }
  }

  static void CUPTIAPI moduleLoaded(void *state, CUpti_CallbackDomain,
                                    CUpti_CallbackId,
                                    const void *data) noexcept {
    auto &replay = *static_cast<Replay *>(state);
    auto *resource = static_cast<const CUpti_ResourceData *>(data);
    if (resource->context != replay.context || !resource->resourceDescriptor)
      return;
    auto *module = static_cast<const CUpti_ModuleResourceData *>(
        resource->resourceDescriptor);
    CUpti_GetCubinCrcParams crc{CUpti_GetCubinCrcParamsSize, module->cubinSize,
                                module->pCubin, 0};
    if (cuptiGetCubinCrc(&crc) != CUPTI_SUCCESS)
      return;
    // Missing images leave PC counts intact; no exceptions may cross the SDK
    // callback.
    try {
      std::lock_guard<std::mutex> guard(replay.files);
      auto path = replay.directory / (std::to_string(crc.cubinCrc) + ".cubin");
      if (!fs::exists(path)) {
        std::ofstream stream(path, std::ios::binary);
        stream.write(module->pCubin, module->cubinSize);
      }
    } catch (const std::exception &) {
    }
  }
};

py::list collect(uint32_t device, uintptr_t context,
                 const std::string &directory, py::function workload) {
  Replay replay{reinterpret_cast<CUcontext>(context), device, directory};
  CUpti_Profiler_Initialize_Params init{
      CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
  check(cuptiProfilerInitialize(&init), "cuptiProfilerInitialize");
  replay.initialized = true;
  CUpti_Device_GetChipName_Params chip{
      CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  chip.deviceIndex = device;
  check(cuptiDeviceGetChipName(&chip), "cuptiDeviceGetChipName");

  std::map<uint64_t, std::string> names;
  std::vector<CUpti_SassMetrics_Config> configs;
  for (auto *name : {"smsp__sass_thread_inst_executed_pred_on",
                     "smsp__sass_sectors_mem_global",
                     "smsp__sass_inst_executed_op_shared_ld",
                     "smsp__sass_inst_executed_op_shared_st"}) {
    CUpti_SassMetrics_GetProperties_Params props{
        CUpti_SassMetrics_GetProperties_Params_STRUCT_SIZE};
    props.pChipName = chip.pChipName;
    props.pMetricName = name;
    check(cuptiSassMetricsGetProperties(&props), name);
    names.emplace(props.metric.metricId, name);
    CUpti_SassMetrics_Config config{};
    config.metricId = props.metric.metricId;
    config.outputGranularity = CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_GPU;
    configs.push_back(config);
  }
  check(cuptiSubscribe(&replay.subscriber, &Replay::moduleLoaded, &replay),
        "cuptiSubscribe");
  check(cuptiEnableCallback(1, replay.subscriber, CUPTI_CB_DOMAIN_RESOURCE,
                            CUPTI_CBID_RESOURCE_MODULE_LOADED),
        "cuptiEnableCallback");
  CUpti_SassMetricsSetConfig_Params cfg{
      CUpti_SassMetricsSetConfig_Params_STRUCT_SIZE};
  cfg.deviceIndex = device;
  cfg.numOfMetricConfig = configs.size();
  cfg.pConfigs = configs.data();
  check(cuptiSassMetricsSetConfig(&cfg), "cuptiSassMetricsSetConfig");
  replay.configured = true;
  CUpti_SassMetricsEnable_Params enable{
      CUpti_SassMetricsEnable_Params_STRUCT_SIZE};
  enable.ctx = replay.context;
  enable.enableLazyPatching = 1;
  check(cuptiSassMetricsEnable(&enable), "cuptiSassMetricsEnable");
  replay.enabled = true;

  workload(); // Caller synchronizes the selected device before returning.
  CUpti_SassMetricsGetDataProperties_Params size{
      CUpti_SassMetricsGetDataProperties_Params_STRUCT_SIZE};
  size.ctx = replay.context;
  check(cuptiSassMetricsGetDataProperties(&size),
        "cuptiSassMetricsGetDataProperties");
  py::list rows;
  if (!size.numOfInstances || !size.numOfPatchedInstructionRecords)
    return rows;
  std::vector<CUpti_SassMetrics_Data> records(
      size.numOfPatchedInstructionRecords);
  std::vector<CUpti_SassMetrics_InstanceValue> values(records.size() *
                                                      size.numOfInstances);
  for (size_t i = 0; i < records.size(); ++i)
    records[i].pInstanceValues = &values[i * size.numOfInstances];
  CUpti_SassMetricsFlushData_Params flush{
      CUpti_SassMetricsFlushData_Params_STRUCT_SIZE};
  flush.ctx = replay.context;
  flush.numOfInstances = size.numOfInstances;
  flush.numOfPatchedInstructionRecords = records.size();
  flush.pMetricsData = records.data();
  check(cuptiSassMetricsFlushData(&flush), "cuptiSassMetricsFlushData");
  CUpti_SassMetricsDisable_Params disable{
      CUpti_SassMetricsDisable_Params_STRUCT_SIZE};
  disable.ctx = replay.context;
  check(cuptiSassMetricsDisable(&disable), "cuptiSassMetricsDisable");
  replay.enabled = false;
  if (disable.numOfDroppedRecords)
    throw std::runtime_error("Incomplete SASS capture: CUPTI dropped records");
  for (const auto &record : records) {
    std::unique_ptr<char, decltype(&std::free)> symbol(
        const_cast<char *>(record.functionName), &std::free);
    for (size_t i = 0; i < size.numOfInstances; ++i) {
      auto &value = record.pInstanceValues[i];
      rows.append(py::make_tuple(record.cubinCrc, record.functionName,
                                 record.functionIndex, record.pcOffset,
                                 names.at(value.metricId), value.value));
    }
  }
  return rows;
}
// Record only launch arguments while CUPTI owns the callback. Occupancy queries
// run after synchronization, outside the callback and without SASS patching.
struct Launches {
  using Row = std::tuple<std::string, uintptr_t, unsigned, size_t, unsigned>;
  CUcontext context;
  bool namesOnly = false;
  bool ordered = true;
  std::thread::id launchThread;
  CUstream launchStream = nullptr;
  std::vector<Row> rows;
  std::mutex mutex;
  CUpti_SubscriberHandle handle = nullptr;
  std::atomic<bool> lost{false};
  ~Launches() {
    if (handle)
      cuptiUnsubscribe(handle);
  }

  static void CUPTIAPI capture(void *state, CUpti_CallbackDomain domain,
                               CUpti_CallbackId id, const void *data) noexcept {
    auto &self = *static_cast<Launches *>(state);
    try {
      std::lock_guard<std::mutex> guard(self.mutex);
      if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
        // A handle from an earlier module lifetime must never reach an SDK
        // query.
        if (!self.namesOnly &&
            static_cast<const CUpti_ResourceData *>(data)->context ==
                self.context)
          self.rows.clear();
        return;
      }
      auto &cb = *static_cast<const CUpti_CallbackData *>(data);
      if (cb.callbackSite != CUPTI_API_EXIT || cb.context != self.context ||
          !cb.functionReturnValue ||
          *static_cast<const CUresult *>(cb.functionReturnValue) !=
              CUDA_SUCCESS)
        return;
      if (id == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
          id == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
        self.ordered = false;
        return;
      }
      auto record = [&](auto function, unsigned x, unsigned y, unsigned z,
                        size_t shared, CUstream stream) {
        if (self.namesOnly) {
          const auto thread = std::this_thread::get_id();
          if (!self.rows.empty() &&
              (self.launchThread != thread || self.launchStream != stream))
            self.ordered = false;
          self.launchThread = thread;
          self.launchStream = stream;
          if (!cb.symbolName)
            self.ordered = false;
        }
        self.rows.emplace_back(cb.symbolName ? cb.symbolName : cb.functionName,
                               reinterpret_cast<uintptr_t>(function), x * y * z,
                               shared, cb.correlationId);
      };
      if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
          id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
        auto &p =
            *static_cast<const cuLaunchKernel_params *>(cb.functionParams);
        record(p.f, p.blockDimX, p.blockDimY, p.blockDimZ, p.sharedMemBytes,
               p.hStream);
      } else {
        auto &p =
            *static_cast<const cuLaunchKernelEx_params *>(cb.functionParams);
        auto &c = *p.config;
        record(p.f, c.blockDimX, c.blockDimY, c.blockDimZ, c.sharedMemBytes,
               c.hStream);
      }
    } catch (...) {
      self.lost = true;
    }
  }
};

void captureLaunches(Launches &launches, const py::function &workload) {
  check(cuptiSubscribe(&launches.handle, &Launches::capture, &launches),
        "cuptiSubscribe");
  for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
                  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
                  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz})
    check(
        cuptiEnableCallback(1, launches.handle, CUPTI_CB_DOMAIN_DRIVER_API, id),
        "launch callback");
  check(cuptiEnableCallback(1, launches.handle, CUPTI_CB_DOMAIN_RESOURCE,
                            CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING),
        "module unload callback");
  if (launches.namesOnly) {
    for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
                    CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz})
      check(cuptiEnableCallback(1, launches.handle, CUPTI_CB_DOMAIN_DRIVER_API,
                                id),
            "graph launch callback");
  }
  workload();
  check(cuptiUnsubscribe(launches.handle), "cuptiUnsubscribe");
  launches.handle = nullptr;
  if (launches.lost)
    throw std::runtime_error("Incomplete CUPTI launch metadata");
}
} // namespace

#ifdef FLAGPRISM_CUPTI_RANGE_REPLAY
py::tuple captureRangeNames(uintptr_t context, const py::function &workload) {
  Launches launches{reinterpret_cast<CUcontext>(context), true};
  captureLaunches(launches, workload);
  py::list names;
  for (const auto &row : launches.rows)
    names.append(py::make_tuple(std::get<0>(row), std::get<4>(row)));
  return py::make_tuple(launches.ordered, std::move(names));
}
void bindRangeReplay(py::module_ &module);
#endif

PYBIND11_MODULE(_sass, module) {
#ifdef FLAGPRISM_CUPTI_RANGE_REPLAY
  bindRangeReplay(module);
#endif
  module.def("collect", &collect);
  module.def("launches", [](uintptr_t context, const py::function &workload) {
    Launches launches{reinterpret_cast<CUcontext>(context)};
    captureLaunches(launches, workload);
    return launches.rows;
  });
}
