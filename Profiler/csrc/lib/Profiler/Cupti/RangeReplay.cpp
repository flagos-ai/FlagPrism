// Independent kernel replay. The SDK owns replay and the range IDs inside
// the counter image. A capture never joins IDs from a foreground execution.
#include <cupti.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <cupti_target.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
py::tuple captureRangeNames(uintptr_t context, const py::function &workload);
namespace {
// CUPTI's size constants can exclude tail padding; sizeof is not equivalent.
#define PARAM(type, name)                                                      \
  CUpti_##type##_Params name { CUpti_##type##_Params_STRUCT_SIZE }
#define CHECK(call) check(call, #call)
void check(CUptiResult rc, const char *operation) {
  if (rc != CUPTI_SUCCESS) {
    const char *reason = nullptr;
    cuptiGetResultString(rc, &reason);
    throw std::runtime_error(std::string(operation) + ": " +
                             (reason ? reason : std::to_string(rc)));
  }
}

struct CounterResourceBusy : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Session {
  CUpti_Profiler_Host_Object *host = nullptr;
  CUpti_RangeProfiler_Object *range = nullptr;
  bool initialized = false;
  bool running = false;
  bool windowOpen = false;
  ~Session() {
    if (windowOpen) {
      PARAM(RangeProfiler_PopRange, pop);
      pop.pRangeProfilerObject = range;
      cuptiRangeProfilerPopRange(&pop);
    }
    if (running) {
      PARAM(RangeProfiler_Stop, stop);
      stop.pRangeProfilerObject = range;
      cuptiRangeProfilerStop(&stop);
    }
    if (range) {
      PARAM(RangeProfiler_Disable, disable);
      disable.pRangeProfilerObject = range;
      cuptiRangeProfilerDisable(&disable);
    }
    if (host) {
      PARAM(Profiler_Host_Deinitialize, close);
      close.pHostObject = host;
      cuptiProfilerHostDeinitialize(&close);
    }
    if (initialized) {
      PARAM(Profiler_DeInitialize, deinit);
      cuptiProfilerDeInitialize(&deinit);
    }
  }
};

py::tuple ranges(size_t device, uintptr_t context,
                 const std::vector<std::string> &metrics, uint32_t maxRanges,
                 py::function workload) {
  std::vector<const char *> names;
  std::vector<uint8_t> availability, config, data;
  Session session; // Tear down SDK objects before freeing their backing images.
  PARAM(Profiler_Initialize, init);
  CHECK(cuptiProfilerInitialize(&init));
  session.initialized = true;
  PARAM(Profiler_GetCounterAvailability, available);
  available.ctx = reinterpret_cast<CUcontext>(context);
  CHECK(cuptiProfilerGetCounterAvailability(&available));
  availability.resize(available.counterAvailabilityImageSize);
  available.pCounterAvailabilityImage = availability.data();
  CHECK(cuptiProfilerGetCounterAvailability(&available));
  PARAM(Device_GetChipName, chip);
  chip.deviceIndex = device;
  CHECK(cuptiDeviceGetChipName(&chip));
  PARAM(Profiler_Host_Initialize, host);
  host.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
  host.pChipName = chip.pChipName;
  host.pCounterAvailabilityImage = availability.data();
  CHECK(cuptiProfilerHostInitialize(&host));
  session.host = host.pHostObject;
  for (const auto &metric : metrics) {
    PARAM(Profiler_Host_GetMetricProperties, properties);
    properties.pHostObject = session.host;
    properties.pMetricName = metric.c_str();
    auto rc = cuptiProfilerHostGetMetricProperties(&properties);
    if (rc == CUPTI_ERROR_INVALID_METRIC_NAME)
      continue;
    check(rc, "cuptiProfilerHostGetMetricProperties");
    names.push_back(metric.c_str());
  }
  if (names.empty())
    throw std::runtime_error(
        "No requested range metrics supported on this device");
  PARAM(Profiler_Host_ConfigAddMetrics, add);
  add.pHostObject = session.host;
  add.ppMetricNames = names.data();
  add.numMetrics = names.size();
  CHECK(cuptiProfilerHostConfigAddMetrics(&add));
  PARAM(Profiler_Host_GetConfigImageSize, configSize);
  configSize.pHostObject = session.host;
  CHECK(cuptiProfilerHostGetConfigImageSize(&configSize));
  config.resize(configSize.configImageSize);
  PARAM(Profiler_Host_GetConfigImage, image);
  image.pHostObject = session.host;
  image.pConfigImage = config.data();
  image.configImageSize = config.size();
  CHECK(cuptiProfilerHostGetConfigImage(&image));
  PARAM(Profiler_Host_GetNumOfPasses, passes);
  passes.pConfigImage = config.data();
  passes.configImageSize = config.size();
  CHECK(cuptiProfilerHostGetNumOfPasses(&passes));

  PARAM(RangeProfiler_Enable, enable);
  enable.ctx = available.ctx;
  CHECK(cuptiRangeProfilerEnable(&enable));
  session.range = enable.pRangeProfilerObject;
  PARAM(RangeProfiler_GetCounterDataSize, size);
  size.pRangeProfilerObject = session.range;
  size.pMetricNames = names.data();
  size.numMetrics = names.size();
  size.maxNumOfRanges = maxRanges;
  size.maxNumRangeTreeNodes = size.maxNumOfRanges;
  CHECK(cuptiRangeProfilerGetCounterDataSize(&size));
  data.resize(size.counterDataSize);
  PARAM(RangeProfiler_CounterDataImage_Initialize, counterImage);
  counterImage.pRangeProfilerObject = session.range;
  counterImage.pCounterData = data.data();
  counterImage.counterDataSize = data.size();
  CHECK(cuptiRangeProfilerCounterDataImageInitialize(&counterImage));
  PARAM(RangeProfiler_SetConfig, set);
  set.pRangeProfilerObject = session.range;
  set.pConfig = config.data();
  set.configSize = config.size();
  set.pCounterDataImage = data.data();
  set.counterDataImageSize = data.size();
  set.range = CUPTI_AutoRange;
  set.replayMode = CUPTI_KernelReplay;
  set.maxRangesPerPass = size.maxNumOfRanges;
  set.minNestingLevel = set.numNestingLevels = set.targetNestingLevel = 1;
  CHECK(cuptiRangeProfilerSetConfig(&set));
  PARAM(RangeProfiler_Start, start);
  start.pRangeProfilerObject = session.range;
  auto status = cuptiRangeProfilerStart(&start);
  if (status == CUPTI_ERROR_HARDWARE_BUSY)
    throw CounterResourceBusy("CUPTI range start: CUPTI_ERROR_HARDWARE_BUSY");
  check(status, "cuptiRangeProfilerStart");
  session.running = true;
  // Open the profiling window even in auto-range mode. Kernels outside this
  // window can execute successfully without contributing any counter records.
  PARAM(RangeProfiler_PushRange, push);
  push.pRangeProfilerObject = session.range;
  push.pRangeName = "workload";
  CHECK(cuptiRangeProfilerPushRange(&push));
  session.windowOpen = true;
  auto launches = captureRangeNames(context, workload);
  PARAM(RangeProfiler_PopRange, pop);
  pop.pRangeProfilerObject = session.range;
  CHECK(cuptiRangeProfilerPopRange(&pop));
  session.windowOpen = false;
  PARAM(RangeProfiler_Stop, stop);
  stop.pRangeProfilerObject = session.range;
  CHECK(cuptiRangeProfilerStop(&stop));
  session.running = false;
  if (!stop.isAllPassSubmitted)
    throw std::runtime_error("Incomplete CUPTI kernel replay");
  PARAM(RangeProfiler_DecodeData, decode);
  decode.pRangeProfilerObject = session.range;
  CHECK(cuptiRangeProfilerDecodeData(&decode));

  PARAM(RangeProfiler_GetCounterDataInfo, info);
  info.pCounterDataImage = data.data();
  info.counterDataImageSize = data.size();
  CHECK(cuptiRangeProfilerGetCounterDataInfo(&info));
  py::list rows;
  for (size_t i = 0; i < info.numTotalRanges; ++i) {
    PARAM(RangeProfiler_CounterData_GetRangeInfo, range);
    range.pCounterDataImage = data.data();
    range.counterDataImageSize = data.size();
    range.rangeIndex = i;
    range.rangeDelimiter = "/";
    CHECK(cuptiRangeProfilerCounterDataGetRangeInfo(&range));
    PARAM(Profiler_Host_EvaluateToGpuValues, eval);
    std::vector<double> values(names.size());
    eval.pHostObject = session.host;
    eval.pCounterDataImage = data.data();
    eval.counterDataImageSize = data.size();
    eval.rangeIndex = i;
    eval.ppMetricNames = names.data();
    eval.numMetrics = names.size();
    eval.pMetricValues = values.data();
    CHECK(cuptiProfilerHostEvaluateToGpuValues(&eval));
    rows.append(py::make_tuple(std::string(range.rangeName), values));
  }
  return py::make_tuple(std::move(launches), std::move(rows),
                        decode.numOfRangeDropped, names, passes.numOfPasses);
}
} // namespace

void bindRangeReplay(py::module_ &module) {
  py::register_exception<CounterResourceBusy>(module, "CounterResourceBusy");
  module.def("ranges", &ranges);
}
