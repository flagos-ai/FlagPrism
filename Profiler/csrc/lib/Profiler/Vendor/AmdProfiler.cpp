#include "Profiler/Vendor/AmdProfiler.h"
#include "Context/Context.h"
#include "Profiler/Profiler.h"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hip.h>
#include <rocprofiler-sdk/pc_sampling.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

// File scope (not namespace proton): also needed by rocprofiler_configure()
// below, which rocprofiler-sdk requires at global scope.
static void checkRocprofiler(rocprofiler_status_t status, const char *op) {
  if (status != ROCPROFILER_STATUS_SUCCESS)
    throw std::runtime_error(std::string(op) + ": rocprofiler-sdk status " +
                             std::to_string(int(status)));
}

namespace proton {
namespace {

thread_local std::vector<RuntimeTraceEventKey> scopes;
thread_local bool inCollector = false;
struct CollectorGuard {
  bool previous = inCollector;
  CollectorGuard() { inCollector = true; }
  ~CollectorGuard() { inCollector = previous; }
};

void checkHip(hipError_t status, const char *op) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(op) + ": " +
                             hipGetErrorString(status));
}

// Launch/copy APIs that can produce a correlated buffer-tracing record
// (kernel dispatch or memory copy/set). Engaging the heavier per-call
// bookkeeping (session membership, hipGetDevice, Launch construction) only
// for these, not every HIP_RUNTIME_API callback, keeps the ENTER-phase
// callback cheap for the many unrelated APIs (hipGetDevice,
// hipPointerGetAttribute, ...) that fire around every real launch.
bool isTrackedLaunchOrCopy(rocprofiler_hip_runtime_api_id_t op) {
  switch (op) {
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleLaunchKernel:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipLaunchKernel:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipExtLaunchKernel:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipLaunchCooperativeKernel:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleLaunchCooperativeKernel:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphLaunch:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipMemcpyAsync:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipMemcpy:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipMemsetAsync:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipMemset:
  case ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleUnload:
    return true;
  default:
    return false;
  }
}

class AmdProfiler final : public Profiler,
                          public OpInterface,
                          public Singleton<AmdProfiler> {
public:
  void configure(bool runtime, bool occupancy, bool resources) {
    runtimeEvents = runtime;
    queryOccupancy = occupancy;
    queryResources = resources;
  }

  // Resets per-agent counter config caching: a session may request a
  // different set of counters than the previous one, and configs are built
  // lazily (see getOrCreateCounterConfig()) the first time each agent is
  // seen under the new request.
  void configureHardwareCounters(std::vector<std::string> counterNames) {
    std::lock_guard<std::mutex> lock(counterConfigMutex);
    requestedCounterNames = std::move(counterNames);
    hardwareCountersEnabled = !requestedCounterNames.empty();
    agentCounterConfigs.clear();
    unresolvedCounterNames.clear();
  }

  // Called once, from rocprofiler_configure()'s tool-init callback, the
  // first time this process touches HIP/HSA (observed to fire even when
  // rocprofiler-sdk is only explicitly linked in, not preloaded as a
  // separate tool, and even after the caller already created HIP contexts).
  void registerRocprofiler(rocprofiler_context_id_t ctx,
                           rocprofiler_buffer_id_t buf) {
    context = ctx;
    buffer = buf;
    ready = true;
  }

  // Called once, from amdToolInit(), after it has attempted to configure PC
  // sampling on every available GPU agent (see amdToolInit() for why that
  // attempt -- like the context/buffer creation it depends on -- must
  // happen there and cannot be deferred: rocprofiler_create_context()
  // returns ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED (confirmed
  // empirically) when called outside the tool's init/configure window).
  // `anyAgentConfigured` is false on RDNA hosts (W7900/R9700), where no
  // agent accepts any PC sampling configuration at all.
  void registerPcSampling(rocprofiler_context_id_t ctx,
                          rocprofiler_buffer_id_t buf, bool anyAgentConfigured) {
    pcSamplingContext = ctx;
    pcSamplingBuffer = buf;
    pcSamplingActive = anyAgentConfigured;
    if (!anyAgentConfigured)
      pcSamplingUnavailableReason =
          "AMD PC sampling unavailable on this host: rocprofiler-sdk only "
          "supports it on CDNA/MI300-series GPUs (confirmed via "
          "rocprofv3 --list-avail), not RDNA (e.g. W7900/R9700)";
  }

  // Called from AmdAdapter::configureRuntimeProfiler() when "instruction"
  // is (or isn't) requested for this session; just gates
  // pcSamplingBufferCallback() and doStart()/doStop(), since the actual
  // rocprofiler-sdk setup already happened (or didn't, on RDNA) once in
  // amdToolInit() -- see registerPcSampling().
  void configurePcSampling(bool enabled) { pcSamplingEnabled = enabled; }

  VendorProfileArtifact collect(const SessionProfileMetadata &meta,
                                const VendorProfilePlan &plan) {
    std::lock_guard<std::mutex> lock(eventMutex);
    VendorProfileArtifact result;
    result.backend = "amd";
    result.importer = "amd_rocprofiler_sdk";
    result.requestedMetrics = plan.requested.vendorMetrics;
    result.degradeReasons = plan.degradeReasons;
    if (attachFailed) {
      result.degradeReasons.push_back(
          "rocprofiler-sdk could not attach: this process already "
          "initialized HIP/HSA (e.g. via a CUDA tensor op) before "
          "`import flagtree.profiler` ran, and rocprofiler-sdk's tool "
          "registration must happen before that. Import flagtree.profiler "
          "before creating any CUDA/HIP tensor to get kernel-level metrics.");
      return result;
    }
    result.enabledMetrics = plan.enabledVendorMetrics;
    for (auto event : events) {
      auto it = launches.find(event.correlationId);
      if (it == launches.end() || !it->second.sessions.count(meta.sessionName))
        continue;
      const auto &launch = it->second;
      // launch.device (from hipGetDevice() in hipApiCallback's ENTER phase)
      // is the HIP-visible-relative ordinal for this process; every event
      // here is keyed by the same correlation id, so it's authoritative
      // regardless of whether the event came from the HIP_RUNTIME_API
      // callback or a rocprofiler-sdk buffer record, and regardless of
      // HIP/CUDA/ROCR_VISIBLE_DEVICES masking.
      event.deviceId = launch.device;
      const bool kernel = !event.vendorMetrics.count("amd.activity_kind");
      VendorMetricAssociation association;
      association.state = VendorMetricState::Collected;
      if (kernel) {
        association.source = "amd_activity";
        event.scopeId = launch.scope.scopeId;
        association.metrics = launch.metrics;
        association.note = launch.error;
        association.metrics["amd.kernel_duration_ns"] =
            double(event.endTimeNs - event.startTimeNs);
        auto sampleIt = pcSamples.find(event.correlationId);
        if (sampleIt != pcSamples.end()) {
          uint64_t total = 0;
          for (const auto &[bucket, count] : sampleIt->second) {
            association.metrics["amd.pcsample." + bucket] = count;
            total += count;
          }
          association.metrics["amd.instruction_samples"] = total;
          pcSamples.erase(sampleIt);
        }
      } else {
        const auto kind =
            std::get<std::string>(event.vendorMetrics.at("amd.activity_kind"));
        if (kind == "host_api") {
          association.source = "amd_runtime_activity";
        } else if (kind == "memory_copy") {
          // Pushed directly from the ROCPROFILER_BUFFER_TRACING_MEMORY_COPY
          // device record in bufferCallback(): bytes/copy_kind are already
          // authoritative, so leave them as-is instead of falling back to
          // the host-side hipMemcpyAsync/hipMemset argument estimate below.
          association.source = "amd_memory_activity";
        } else if (!launch.memoryKind.empty()) {
          association.source = "amd_runtime_activity";
          event.vendorMetrics["amd.activity_kind"] = launch.memoryKind;
          event.vendorMetrics["amd.bytes"] = launch.bytes;
          event.vendorMetrics["amd.copy_kind"] = launch.copyKind;
          event.vendorMetrics["amd.byte_count_source"] =
              std::string("hip_api_parameters");
        } else {
          association.source = "amd_runtime_activity";
        }
      }
      association.metrics.insert(event.vendorMetrics.begin(),
                                 event.vendorMetrics.end());
      association.runtimeEvent = std::move(event);
      result.associations.push_back(std::move(association));
    }
    for (const auto &cap : {"theoretical_occupancy", "resource_usage"}) {
      if (std::find(result.enabledMetrics.begin(), result.enabledMetrics.end(),
                    cap) == result.enabledMetrics.end())
        continue;
      const auto key = std::string(cap) == "resource_usage"
                           ? "amd.registers_per_thread(pty)"
                           : "amd.theoretical_occupancy_pct(pty)";
      size_t missing = 0, available = 0;
      for (const auto &a : result.associations)
        if (a.source == "amd_activity") {
          if (a.metrics.count(key))
            ++available;
          else
            ++missing;
        }
      if (missing)
        result.degradeReasons.push_back(std::string(cap) + " unavailable for " +
                                        std::to_string(missing) +
                                        " kernels; see association notes");
      if (!available)
        result.enabledMetrics.erase(std::remove(result.enabledMetrics.begin(),
                                                result.enabledMetrics.end(),
                                                cap),
                                    result.enabledMetrics.end());
    }
    if (std::find(result.enabledMetrics.begin(), result.enabledMetrics.end(),
                  "hardware_counters") != result.enabledMetrics.end()) {
      bool anyCounterValue = false;
      for (const auto &a : result.associations)
        if (a.source == "amd_activity")
          for (const auto &[name, value] : a.metrics)
            if (name.rfind("amd.hwcounter.", 0) == 0) {
              anyCounterValue = true;
              break;
            }
      std::vector<std::string> unresolved;
      {
        std::lock_guard<std::mutex> lock(counterConfigMutex);
        unresolved = unresolvedCounterNames;
      }
      if (!unresolved.empty()) {
        std::ostringstream names;
        for (size_t i = 0; i < unresolved.size(); ++i)
          names << (i ? ", " : "") << unresolved[i];
        result.degradeReasons.push_back(
            "AMD hardware counters not available on this agent: " +
            names.str());
      }
      if (!anyCounterValue) {
        result.degradeReasons.push_back(
            "hardware_counters requested but no counter values were "
            "collected; check amd_hardware_counters counter names");
        result.enabledMetrics.erase(
            std::remove(result.enabledMetrics.begin(),
                       result.enabledMetrics.end(), "hardware_counters"),
            result.enabledMetrics.end());
      }
    }
    if (std::find(result.enabledMetrics.begin(), result.enabledMetrics.end(),
                  "instruction") != result.enabledMetrics.end()) {
      // pcSamplingUnavailableReason is set once in registerPcSampling(),
      // during the tool-init window, before any session (and thus any
      // collect() call) can exist -- safe to read without a lock.
      const std::string &unavailableReason = pcSamplingUnavailableReason;
      bool anySample = false;
      for (const auto &a : result.associations)
        if (a.source == "amd_activity" &&
            a.metrics.count("amd.instruction_samples")) {
          anySample = true;
          break;
        }
      if (!unavailableReason.empty())
        result.degradeReasons.push_back(unavailableReason);
      if (!anySample) {
        if (unavailableReason.empty())
          result.degradeReasons.push_back(
              "instruction requested but no PC samples were collected "
              "(sampling is probabilistic; very short-lived sessions may "
              "legitimately see none)");
        result.enabledMetrics.erase(
            std::remove(result.enabledMetrics.begin(),
                       result.enabledMetrics.end(), "instruction"),
            result.enabledMetrics.end());
      }
    }
    for (const auto &metric : plan.requested.vendorMetrics)
      if (metric.required &&
          std::find(result.enabledMetrics.begin(), result.enabledMetrics.end(),
                    metric.name) == result.enabledMetrics.end())
        throw std::runtime_error("Required AMD metric unavailable: " +
                                 metric.name);
    return result;
  }

  static void hipApiCallback(rocprofiler_callback_tracing_record_t record,
                             rocprofiler_user_data_t *, void *) noexcept;
  static void bufferCallback(rocprofiler_context_id_t, rocprofiler_buffer_id_t,
                             rocprofiler_record_header_t **headers,
                             size_t numHeaders, void *, uint64_t) noexcept;
  static void
  dispatchCountingCallback(rocprofiler_dispatch_counting_service_data_t data,
                           rocprofiler_counter_config_id_t *config,
                           rocprofiler_user_data_t *, void *) noexcept;
  static void dispatchCountingRecordCallback(
      rocprofiler_dispatch_counting_service_data_t data,
      rocprofiler_counter_record_t *records, size_t numRecords,
      rocprofiler_user_data_t, void *) noexcept;
  static void pcSamplingBufferCallback(rocprofiler_context_id_t,
                                      rocprofiler_buffer_id_t,
                                      rocprofiler_record_header_t **headers,
                                      size_t numHeaders, void *,
                                      uint64_t) noexcept;

  rocprofiler_context_id_t context{0};
  rocprofiler_buffer_id_t buffer{0};
  bool ready = false;

private:
  // Resolves (once per agent, cached) which of requestedCounterNames this
  // agent actually supports, builds a rocprofiler_counter_config_id_t for
  // them, and records the id->name mapping used by
  // dispatchCountingRecordCallback(). Returns a zero-handle config (collects
  // nothing) if none of the requested names matched.
  rocprofiler_counter_config_id_t
  getOrCreateCounterConfig(rocprofiler_agent_id_t agentId) {
    std::lock_guard<std::mutex> lock(counterConfigMutex);
    auto cached = agentCounterConfigs.find(agentId.handle);
    if (cached != agentCounterConfigs.end())
      return cached->second;
    std::vector<rocprofiler_counter_id_t> available;
    rocprofiler_iterate_agent_supported_counters(
        agentId,
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t *counters,
           size_t numCounters, void *data) {
          auto *out = static_cast<std::vector<rocprofiler_counter_id_t> *>(data);
          out->insert(out->end(), counters, counters + numCounters);
          return ROCPROFILER_STATUS_SUCCESS;
        },
        &available);
    std::vector<rocprofiler_counter_id_t> resolved;
    std::set<std::string> matched;
    for (auto counterId : available) {
      rocprofiler_counter_info_v0_t info{};
      if (rocprofiler_query_counter_info(
              counterId, ROCPROFILER_COUNTER_INFO_VERSION_0, &info) !=
          ROCPROFILER_STATUS_SUCCESS)
        continue;
      if (!info.name)
        continue;
      const std::string name = info.name;
      if (std::find(requestedCounterNames.begin(), requestedCounterNames.end(),
                    name) == requestedCounterNames.end())
        continue;
      resolved.push_back(counterId);
      counterIdToName[counterId.handle] = name;
      matched.insert(name);
    }
    rocprofiler_counter_config_id_t configId{0};
    if (!resolved.empty())
      checkRocprofiler(rocprofiler_create_counter_config(
                           agentId, resolved.data(), resolved.size(), &configId),
                       "create counter config");
    for (const auto &name : requestedCounterNames)
      if (!matched.count(name) &&
          std::find(unresolvedCounterNames.begin(), unresolvedCounterNames.end(),
                    name) == unresolvedCounterNames.end())
        unresolvedCounterNames.push_back(name);
    agentCounterConfigs[agentId.handle] = configId;
    return configId;
  }

  struct Launch {
    RuntimeTraceEventKey scope;
    std::set<std::string> sessions;
    hipFunction_t function = nullptr;
    uint64_t threads = 0, shared = 0;
    std::map<std::string, MetricValueType> metrics;
    std::string error;
    int device = 0;
    uint64_t begin = 0, bytes = 0, copyKind = 0;
    std::string apiName, memoryKind;
  };
  std::mutex eventMutex;
  std::unordered_map<uint64_t, Launch> launches;
  std::vector<RuntimeTraceEventKey> events;
  std::set<int> devices;
  bool runtimeEvents = false, queryOccupancy = false, queryResources = false;
  std::string callbackError;

  // Hardware counters (rocprofiler-sdk dispatch_counting_service). Guarded
  // separately from eventMutex because counter config resolution
  // (rocprofiler_iterate_agent_supported_counters/create_counter_config) can
  // run from the dispatch callback, which must stay cheap and must not
  // nest under eventMutex while hipApiCallback/bufferCallback hold it.
  std::mutex counterConfigMutex;
  std::vector<std::string> requestedCounterNames;
  std::vector<std::string> unresolvedCounterNames;
  std::unordered_map<uint64_t, rocprofiler_counter_config_id_t>
      agentCounterConfigs;
  std::unordered_map<uint64_t, std::string> counterIdToName;
  std::atomic<bool> hardwareCountersEnabled{false};

  // PC sampling ("instruction" vendor metric), CDNA/MI300-only. Separate
  // context/buffer from the main context: rocprofiler-sdk documents PC
  // sampling and counter collection as unable to share one context.
  // Context/buffer creation and per-agent configuration happen once, in
  // amdToolInit() (see registerPcSampling()); pcSamplingActive and
  // pcSamplingUnavailableReason are write-once during that same call,
  // before any session can exist, so they need no lock thereafter.
  rocprofiler_context_id_t pcSamplingContext{0};
  rocprofiler_buffer_id_t pcSamplingBuffer{0};
  bool pcSamplingActive = false;
  std::atomic<bool> pcSamplingEnabled{false};
  std::string pcSamplingUnavailableReason;
  // correlation_id.internal -> {bucket name -> sample count}, where bucket
  // is an instruction-type or not-issued-reason name for STOCHASTIC
  // sampling, or a flat "sample" count for HOST_TRAP. Guarded by
  // eventMutex (like events/launches), since this is collected data
  // written from the buffer callback, not config state.
  std::unordered_map<uint64_t, std::map<std::string, uint64_t>> pcSamples;

  void startOp(const Scope &scope) override {
    RuntimeTraceEventKey event;
    event.scopeId = scope.scopeId;
    event.opName = scope.name;
    scopes.push_back(std::move(event));
  }
  void stopOp(const Scope &) override {
    if (!scopes.empty())
      scopes.pop_back();
  }

  void resolveResources() {
    std::lock_guard<std::mutex> lock(eventMutex);
    for (const auto &event : events) {
      if (event.vendorMetrics.count("amd.activity_kind"))
        continue;
      auto it = launches.find(event.correlationId);
      if (it == launches.end())
        continue;
      auto &launch = it->second;
      if (!launch.error.empty() ||
          launch.metrics.count("amd.registers_per_thread(pty)"))
        continue;
      if (!launch.function || !launch.threads) {
        launch.error = "Function/geometry unavailable (not a "
                       "hipModuleLaunchKernel-style launch, or graph replay)";
        continue;
      }
      // launch.device (captured via hipGetDevice() in hipApiCallback's ENTER
      // phase) is the HIP-visible-relative ordinal for this process; the
      // rocprofiler-sdk agent id on `event` has no notion of
      // HIP/CUDA/ROCR_VISIBLE_DEVICES masking and must not be used here.
      auto status = hipSetDevice(launch.device);
      if (queryResources && status == hipSuccess) {
        for (const auto &[attr, name] :
             std::vector<std::pair<hipFunction_attribute, const char *>>{
                 {HIP_FUNC_ATTRIBUTE_NUM_REGS, "amd.registers_per_thread(pty)"},
                 {HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                  "amd.static_shared_memory_bytes(pty)"},
                 {HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                  "amd.local_memory_bytes_per_thread(pty)"}}) {
          int value = 0;
          status = hipFuncGetAttribute(&value, attr, launch.function);
          if (status != hipSuccess)
            break;
          launch.metrics[name] = uint64_t(value);
        }
      }
      if (queryOccupancy && status == hipSuccess) {
        int blocks = 0, maxThreads = 0;
        status = hipDeviceGetAttribute(
            &maxThreads, hipDeviceAttributeMaxThreadsPerMultiProcessor,
            launch.device);
        if (status == hipSuccess)
          status = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks, launch.function, launch.threads, launch.shared);
        if (status == hipSuccess && blocks > 0 && maxThreads > 0 &&
            uint64_t(blocks) * launch.threads <= uint64_t(maxThreads)) {
          launch.metrics["amd.active_blocks_per_cu(pty)"] = uint64_t(blocks);
          launch.metrics["amd.threads_per_block(pty)"] = launch.threads;
          launch.metrics["amd.max_threads_per_cu(pty)"] = uint64_t(maxThreads);
          launch.metrics["amd.theoretical_occupancy_pct(pty)"] =
              100.0 * blocks * launch.threads / maxThreads;
          launch.metrics["amd.occupancy_source(pty)"] =
              std::string("hip_module_occupancy_api");
        } else if (status == hipSuccess)
          launch.error = "Invalid SDK occupancy limits";
      }
      if (status != hipSuccess)
        launch.error = hipGetErrorString(status);
    }
  }

  // rocprofiler-sdk's tool-registration model requires some library
  // exporting rocprofiler_configure() to already be loaded before this
  // process's first HIP/HSA activity (confirmed: calling
  // rocprofiler_force_configure() afterwards returns
  // ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED, not success). Most
  // real scripts do `import torch` (which touches HIP on first tensor op)
  // before `from flagtree import profiler`, so `ready` is commonly false
  // the first time doStart() runs. Degrade explicitly rather than crash
  // the whole profiling session: launch_stats/kernel_duration/etc. are
  // then reported unavailable with a clear reason instead of a thrown
  // exception, matching this project's "no placeholder success" policy.
  bool attachFailed = false;

  void doStart() override {
    if (!ready) {
      attachFailed = true;
      return;
    }
    attachFailed = false;
    CollectorGuard guard;
    {
      std::lock_guard<std::mutex> lock(eventMutex);
      events.clear();
      launches.clear();
      devices.clear();
      pcSamples.clear();
      callbackError.clear();
    }
    checkRocprofiler(rocprofiler_start_context(context), "start context");
    if (pcSamplingActive && pcSamplingEnabled)
      checkRocprofiler(rocprofiler_start_context(pcSamplingContext),
                       "start pc sampling context");
  }
  void doFlush() override {
    if (attachFailed)
      return;
    CollectorGuard guard;
    int original = 0;
    checkHip(hipGetDevice(&original), "get current device");
    struct Restore {
      int id;
      ~Restore() { (void)hipSetDevice(id); }
    } restore{original};
    std::set<int> touched;
    {
      std::lock_guard<std::mutex> lock(eventMutex);
      touched = devices;
    }
    touched.insert(original);
    for (int device : touched) {
      checkHip(hipSetDevice(device), "select flush device");
      checkHip(hipDeviceSynchronize(), "synchronize flush device");
    }
    // Flush and poll: give the buffer-writer thread a chance to deliver
    // records for dispatches that completed right at flush time. A single
    // fixed delay is not reliable -- reproduced empirically on real
    // hardware (most often for the very first tracked dispatch in a
    // process): a kernel-dispatch record can arrive well after a short
    // delay, and in rare cases not within any bounded wait this profiler
    // controls at all (root cause not fully pinned down; suspected to be
    // a rocprofiler-sdk/HSA-level race installing queue interception,
    // since the paired host-side HIP_RUNTIME_API callback for the same
    // launch is unaffected). Retry while the event count keeps growing,
    // bounded so a persistently stalled delivery can't hang finalize()
    // indefinitely; this measurably reduces but does not eliminate the
    // chance of losing a dispatch's device-side record.
    size_t previousEventCount;
    {
      std::lock_guard<std::mutex> lock(eventMutex);
      previousEventCount = events.size();
    }
    for (int attempt = 0; attempt < 6; ++attempt) {
      checkRocprofiler(rocprofiler_flush_buffer(buffer), "flush buffer");
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      size_t currentEventCount;
      {
        std::lock_guard<std::mutex> lock(eventMutex);
        currentEventCount = events.size();
      }
      if (currentEventCount == previousEventCount)
        break;
      previousEventCount = currentEventCount;
    }
    if (pcSamplingActive && pcSamplingEnabled)
      checkRocprofiler(rocprofiler_flush_buffer(pcSamplingBuffer),
                       "flush pc sampling buffer");
    if (queryOccupancy || queryResources)
      resolveResources();
    std::lock_guard<std::mutex> lock(eventMutex);
    if (!callbackError.empty())
      throw std::runtime_error(callbackError);
  }
  void doStop() override {
    if (attachFailed)
      return;
    CollectorGuard guard;
    checkRocprofiler(rocprofiler_stop_context(context), "stop context");
    if (pcSamplingActive && pcSamplingEnabled)
      checkRocprofiler(rocprofiler_stop_context(pcSamplingContext),
                       "stop pc sampling context");
  }

public:
  bool rocprofilerAttachFailed() const { return attachFailed; }
};

void AmdProfiler::hipApiCallback(rocprofiler_callback_tracing_record_t record,
                                 rocprofiler_user_data_t *,
                                 void *) noexcept {
  if (inCollector ||
      record.kind != ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API)
    return;
  auto &self = instance();
  try {
    CollectorGuard guard;
    const auto correlationId = record.correlation_id.internal;
    const auto op =
        rocprofiler_hip_runtime_api_id_t(record.operation);
    if (record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT) {
      if (!self.runtimeEvents || !isTrackedLaunchOrCopy(op))
        return;
      rocprofiler_timestamp_t end = 0;
      rocprofiler_get_timestamp(&end);
      std::lock_guard<std::mutex> lock(self.eventMutex);
      auto it = self.launches.find(correlationId);
      if (it != self.launches.end() && end > it->second.begin) {
        RuntimeTraceEventKey event;
        event.correlationId = correlationId;
        event.startTimeNs = it->second.begin;
        event.endTimeNs = end;
        event.opName = it->second.apiName;
        event.deviceId = it->second.device;
        event.streamId = 1000000ULL + uint64_t(record.thread_id);
        event.vendorMetrics["amd.activity_kind"] = std::string("host_api");
        event.vendorMetrics["amd.timestamp_source"] =
            std::string("rocprofiler_sdk_callback_host");
        event.vendorMetrics["amd.host_thread_id"] =
            uint64_t(record.thread_id);
        self.events.push_back(std::move(event));
      }
      return;
    }
    if (record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER ||
        !isTrackedLaunchOrCopy(op))
      return;
    Launch launch;
    if (!scopes.empty())
      launch.scope = scopes.back();
    {
      std::shared_lock<std::shared_mutex> lock(self.mutex);
      for (auto *d : self.dataSet)
        launch.sessions.insert(d->getPath());
    }
    int device = -1;
    if (!launch.sessions.empty())
      checkHip(hipGetDevice(&device), "get launch device");
    launch.device = device;
    if (self.runtimeEvents && !launch.sessions.empty()) {
      rocprofiler_get_timestamp(&launch.begin);
      launch.apiName = "hip_api";
    }
    auto *data =
        static_cast<rocprofiler_callback_tracing_hip_api_data_t *>(
            record.payload);
    if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipMemcpyAsync) {
      launch.memoryKind = "memcpy";
      launch.bytes = data->args.hipMemcpyAsync.sizeBytes;
      launch.copyKind = data->args.hipMemcpyAsync.kind;
    } else if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipMemcpy) {
      launch.memoryKind = "memcpy";
      launch.bytes = data->args.hipMemcpy.sizeBytes;
      launch.copyKind = data->args.hipMemcpy.kind;
    } else if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipMemsetAsync) {
      launch.memoryKind = "memset";
      launch.bytes = data->args.hipMemsetAsync.sizeBytes;
    } else if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipMemset) {
      launch.memoryKind = "memset";
      launch.bytes = data->args.hipMemset.sizeBytes;
    } else if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleLaunchKernel) {
      const auto &p = data->args.hipModuleLaunchKernel;
      launch.function = p.func;
      launch.threads = uint64_t(p.blockDimX) * p.blockDimY * p.blockDimZ;
      launch.shared = p.sharedMemBytes;
      launch.metrics = {{"amd.grid_x(pty)", uint64_t(p.gridDimX)},
                        {"amd.grid_y(pty)", uint64_t(p.gridDimY)},
                        {"amd.grid_z(pty)", uint64_t(p.gridDimZ)},
                        {"amd.block_x(pty)", uint64_t(p.blockDimX)},
                        {"amd.block_y(pty)", uint64_t(p.blockDimY)},
                        {"amd.block_z(pty)", uint64_t(p.blockDimZ)},
                        {"amd.dynamic_shared_memory_bytes(pty)", launch.shared}};
    } else if (op == ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleLaunchCooperativeKernel) {
      const auto &p = data->args.hipModuleLaunchCooperativeKernel;
      launch.function = p.func;
      launch.threads = uint64_t(p.blockDimX) * p.blockDimY * p.blockDimZ;
      launch.shared = p.sharedMemBytes;
      launch.metrics = {{"amd.grid_x(pty)", uint64_t(p.gridDimX)},
                        {"amd.grid_y(pty)", uint64_t(p.gridDimY)},
                        {"amd.grid_z(pty)", uint64_t(p.gridDimZ)},
                        {"amd.block_x(pty)", uint64_t(p.blockDimX)},
                        {"amd.block_y(pty)", uint64_t(p.blockDimY)},
                        {"amd.block_z(pty)", uint64_t(p.blockDimZ)},
                        {"amd.dynamic_shared_memory_bytes(pty)", launch.shared}};
    }
    std::lock_guard<std::mutex> lock(self.eventMutex);
    if (device >= 0)
      self.devices.insert(device);
    if (!launch.sessions.empty())
      self.launches[correlationId] = std::move(launch);
  } catch (const std::exception &e) {
    auto &s = instance();
    std::lock_guard<std::mutex> lock(s.eventMutex);
    s.callbackError = e.what();
  }
}

void AmdProfiler::bufferCallback(rocprofiler_context_id_t,
                                 rocprofiler_buffer_id_t,
                                 rocprofiler_record_header_t **headers,
                                 size_t numHeaders, void *,
                                 uint64_t) noexcept {
  auto &self = instance();
  try {
    CollectorGuard guard;
    std::lock_guard<std::mutex> lock(self.eventMutex);
    for (size_t i = 0; i < numHeaders; ++i) {
      auto *header = headers[i];
      if (header->category != ROCPROFILER_BUFFER_CATEGORY_TRACING)
        continue;
      if (header->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) {
        auto *rec =
            static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t *>(
                header->payload);
        if (rec->end_timestamp <= rec->start_timestamp) {
          self.callbackError = "AMD kernel has invalid device timestamps";
          continue;
        }
        RuntimeTraceEventKey event;
        event.correlationId = rec->correlation_id.internal;
        event.startTimeNs = rec->start_timestamp;
        event.endTimeNs = rec->end_timestamp;
        // deviceId is filled in later from the matching Launch (see
        // collect()): the rocprofiler-sdk agent id this record carries has
        // no notion of HIP/CUDA/ROCR_VISIBLE_DEVICES masking.
        event.streamId = rec->dispatch_info.queue_id.handle;
        self.events.push_back(std::move(event));
      } else if (header->kind == ROCPROFILER_BUFFER_TRACING_MEMORY_COPY) {
        auto *rec =
            static_cast<rocprofiler_buffer_tracing_memory_copy_record_t *>(
                header->payload);
        if (rec->end_timestamp <= rec->start_timestamp) {
          self.callbackError = "AMD memory copy has invalid device timestamps";
          continue;
        }
        RuntimeTraceEventKey event;
        event.correlationId = rec->correlation_id.internal;
        event.startTimeNs = rec->start_timestamp;
        event.endTimeNs = rec->end_timestamp;
        // deviceId is filled in later from the matching Launch (see
        // collect()); dst_agent_id/src_agent_id have no notion of
        // HIP/CUDA/ROCR_VISIBLE_DEVICES masking.
        // Marks this as a device-side memory activity record (distinct from
        // both "host_api" and the implicit kernel-dispatch default below) so
        // collect() keeps its authoritative bytes/direction instead of
        // overwriting them with the host-side hipMemcpyAsync/hipMemset
        // argument estimate captured in Launch.
        event.vendorMetrics["amd.activity_kind"] = std::string("memory_copy");
        event.vendorMetrics["amd.bytes"] = uint64_t(rec->bytes);
        // GB/s from the device-side byte count and duration (1 byte/ns ==
        // 1e9 bytes/s == 1 GB/s, so bytes/duration_ns needs no extra
        // scaling factor). This is achieved bandwidth for this specific
        // transfer, not a theoretical/peak figure -- matches how NVIDIA's
        // memory_bandwidth_gb_s vendor metric is defined.
        event.vendorMetrics["amd.bandwidth_gb_s"] =
            double(rec->bytes) /
            double(rec->end_timestamp - rec->start_timestamp);
        event.vendorMetrics["amd.copy_kind"] = [&] {
          switch (rec->operation) {
          case ROCPROFILER_MEMORY_COPY_HOST_TO_DEVICE:
            return std::string("host_to_device");
          case ROCPROFILER_MEMORY_COPY_DEVICE_TO_HOST:
            return std::string("device_to_host");
          case ROCPROFILER_MEMORY_COPY_DEVICE_TO_DEVICE:
            return std::string("device_to_device");
          case ROCPROFILER_MEMORY_COPY_HOST_TO_HOST:
            return std::string("host_to_host");
          default:
            return std::string("unknown");
          }
        }();
        event.vendorMetrics["amd.byte_count_source"] =
            std::string("rocprofiler_sdk_device_record");
        self.events.push_back(std::move(event));
      }
    }
  } catch (const std::exception &e) {
    std::lock_guard<std::mutex> lock(self.eventMutex);
    self.callbackError = e.what();
  }
}

// Invoked by rocprofiler-sdk just before a kernel dispatch is enqueued; must
// stay cheap. Leaving *config untouched (its default-initialized zero
// handle) collects no counters for this dispatch, which is how
// hardwareCountersEnabled==false (the common case) short-circuits here
// without any extra registration/deregistration dance.
void AmdProfiler::dispatchCountingCallback(
    rocprofiler_dispatch_counting_service_data_t data,
    rocprofiler_counter_config_id_t *config, rocprofiler_user_data_t *,
    void *) noexcept {
  auto &self = instance();
  if (!self.hardwareCountersEnabled)
    return;
  try {
    auto configId = self.getOrCreateCounterConfig(data.dispatch_info.agent_id);
    if (configId.handle != 0)
      *config = configId;
  } catch (const std::exception &e) {
    std::lock_guard<std::mutex> lock(self.eventMutex);
    self.callbackError = e.what();
  }
}

// Invoked after the dispatch completes with the counter values requested by
// dispatchCountingCallback() for the same dispatch. correlation_id.internal
// is the same numbering space bufferCallback()/hipApiCallback() use, so the
// values are folded directly into the matching Launch's metrics map: they
// ride along with the kernel's other launch metrics (grid/block/...) into
// the single "amd_activity" association collect() already builds for this
// correlation id, rather than needing a separate association/source.
void AmdProfiler::dispatchCountingRecordCallback(
    rocprofiler_dispatch_counting_service_data_t data,
    rocprofiler_counter_record_t *records, size_t numRecords,
    rocprofiler_user_data_t, void *) noexcept {
  auto &self = instance();
  try {
    CollectorGuard guard;
    std::lock_guard<std::mutex> lock(self.eventMutex);
    auto it = self.launches.find(data.correlation_id.internal);
    if (it == self.launches.end())
      return;
    std::lock_guard<std::mutex> counterLock(self.counterConfigMutex);
    for (size_t i = 0; i < numRecords; ++i) {
      rocprofiler_counter_id_t counterId{0};
      if (rocprofiler_query_record_counter_id(records[i].id, &counterId) !=
          ROCPROFILER_STATUS_SUCCESS)
        continue;
      auto nameIt = self.counterIdToName.find(counterId.handle);
      if (nameIt == self.counterIdToName.end())
        continue;
      it->second.metrics["amd.hwcounter." + nameIt->second] =
          records[i].counter_value;
    }
  } catch (const std::exception &e) {
    std::lock_guard<std::mutex> lock(self.eventMutex);
    self.callbackError = e.what();
  }
}

void AmdProfiler::pcSamplingBufferCallback(rocprofiler_context_id_t,
                                           rocprofiler_buffer_id_t,
                                           rocprofiler_record_header_t **headers,
                                           size_t numHeaders, void *,
                                           uint64_t) noexcept {
  auto &self = instance();
  if (!self.pcSamplingEnabled)
    return;
  try {
    CollectorGuard guard;
    std::lock_guard<std::mutex> lock(self.eventMutex);
    for (size_t i = 0; i < numHeaders; ++i) {
      auto *header = headers[i];
      if (header->category != ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING)
        continue;
      if (header->kind == ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE) {
        auto *rec = static_cast<rocprofiler_pc_sampling_record_stochastic_v0_t *>(
            header->payload);
        auto &buckets = self.pcSamples[rec->correlation_id.internal];
        if (rec->wave_issued) {
          const char *name = rocprofiler_get_pc_sampling_instruction_type_name(
              static_cast<rocprofiler_pc_sampling_instruction_type_t>(
                  rec->inst_type));
          ++buckets[name ? name : "unknown"];
        } else {
          const char *name =
              rocprofiler_get_pc_sampling_instruction_not_issued_reason_name(
                  static_cast<rocprofiler_pc_sampling_instruction_not_issued_reason_t>(
                      rec->snapshot.reason_not_issued));
          ++buckets[name ? name : "unknown"];
        }
      } else if (header->kind ==
                ROCPROFILER_PC_SAMPLING_RECORD_HOST_TRAP_V0_SAMPLE) {
        auto *rec = static_cast<rocprofiler_pc_sampling_record_host_trap_v0_t *>(
            header->payload);
        ++self.pcSamples[rec->correlation_id.internal]["sample"];
      }
      // ROCPROFILER_PC_SAMPLING_RECORD_INVALID_SAMPLE/NONE: skip.
    }
  } catch (const std::exception &e) {
    std::lock_guard<std::mutex> lock(self.eventMutex);
    self.callbackError = e.what();
  }
}

class AmdImporter final : public VendorMetricsImporter {
public:
  std::string getName() const override { return "amd_rocprofiler_sdk"; }
  VendorProfileArtifact import(const SessionProfileMetadata &m,
                               const VendorProfilePlan &p) const override {
    return AmdProfiler::instance().collect(m, p);
  }
};

} // namespace

VendorProfilePlan
AmdAdapter::makePlan(const VendorProfileOptions &options) const {
  VendorProfilePlan plan;
  plan.requested = options;
  auto required = options.adapterOptions.find("require_metrics");
  bool require = false;
  if (required != options.adapterOptions.end()) {
    if (required->second != "true" && required->second != "false")
      throw std::invalid_argument("require_metrics must be true or false");
    require = required->second == "true";
  }
  if (require)
    for (auto &request : plan.requested.vendorMetrics)
      request.required = true;
  plan.runtimeBaseEnabled = options.runtimeBaseEnabled;
  const auto supported = getSupportedVendorMetrics();
  for (const auto &metric : plan.requested.vendorMetrics) {
    if (std::find(supported.begin(), supported.end(), metric.name) !=
        supported.end())
      plan.enabledVendorMetrics.push_back(metric.name);
    else {
      if (metric.required)
        throw std::runtime_error("AMD metric unsupported: " + metric.name);
      plan.disabledVendorMetrics.push_back(metric.name);
      plan.degradeReasons.push_back("AMD metric unsupported: " + metric.name);
    }
  }
  // rocprofiler-sdk documents PC sampling ("instruction") and counter
  // collection ("hardware_counters") as unable to share a context; mirrors
  // NVIDIA's precedent (hardware counters take precedence over PC sampling
  // when both are requested -- see NvidiaAdapter.cpp).
  if (std::find(plan.enabledVendorMetrics.begin(),
                plan.enabledVendorMetrics.end(),
                "hardware_counters") != plan.enabledVendorMetrics.end() &&
      std::find(plan.enabledVendorMetrics.begin(),
                plan.enabledVendorMetrics.end(),
                "instruction") != plan.enabledVendorMetrics.end()) {
    plan.enabledVendorMetrics.erase(
        std::remove(plan.enabledVendorMetrics.begin(),
                   plan.enabledVendorMetrics.end(), "instruction"),
        plan.enabledVendorMetrics.end());
    plan.disabledVendorMetrics.push_back("instruction");
    plan.degradeReasons.push_back(
        "AMD hardware_counters and instruction (PC sampling) cannot share a "
        "rocprofiler-sdk context; hardware_counters takes precedence when "
        "both are requested");
  }
  return plan;
}

void AmdAdapter::configureRuntimeProfiler(const std::string &,
                                          const VendorProfilePlan &plan) const {
  auto it = plan.requested.adapterOptions.find("runtime_events");
  auto runtime =
      it == plan.requested.adapterOptions.end() ? "false" : it->second;
  if (runtime != "true" && runtime != "false" && runtime != "1" &&
      runtime != "0")
    throw std::invalid_argument("runtime_events must be true, false, 1 or 0");
  it = plan.requested.adapterOptions.find("device_id");
  if (it != plan.requested.adapterOptions.end()) {
    int count = 0;
    checkHip(hipGetDeviceCount(&count), "get device count");
    if (it->second.empty() ||
        it->second.find_first_not_of("0123456789") != std::string::npos ||
        std::stoull(it->second) >= uint64_t(count))
      throw std::invalid_argument("device_id outside visible AMD device range");
  }
  const auto &enabled = plan.enabledVendorMetrics;
  AmdProfiler::instance().configure(
      runtime == "true" || runtime == "1",
      std::find(enabled.begin(), enabled.end(), "theoretical_occupancy") !=
          enabled.end(),
      std::find(enabled.begin(), enabled.end(), "resource_usage") !=
          enabled.end());
  std::vector<std::string> counterNames;
  if (std::find(enabled.begin(), enabled.end(), "hardware_counters") !=
      enabled.end()) {
    it = plan.requested.adapterOptions.find("amd_hardware_counters");
    if (it == plan.requested.adapterOptions.end() || it->second.empty())
      throw std::invalid_argument(
          "hardware_counters requires amd_hardware_counters (a "
          "comma-separated list of rocprofiler-sdk counter names, e.g. "
          "SQ_WAVES,GRBM_GUI_ACTIVE)");
    std::stringstream stream(it->second);
    std::string name;
    while (std::getline(stream, name, ','))
      if (!name.empty())
        counterNames.push_back(name);
  }
  AmdProfiler::instance().configureHardwareCounters(std::move(counterNames));
  AmdProfiler::instance().configurePcSampling(
      std::find(enabled.begin(), enabled.end(), "instruction") !=
      enabled.end());
}

Profiler *AmdAdapter::getRuntimeProfiler() const {
  return &AmdProfiler::instance();
}

std::unique_ptr<VendorMetricsImporter> AmdAdapter::createImporter() const {
  return std::make_unique<AmdImporter>();
}

} // namespace proton

// rocprofiler-sdk tool registration entry point. The ROCm runtime discovers
// and invokes this via librocprofiler-register's auto-discovery the first
// time this process touches HIP/HSA, regardless of whether this file is a
// preloaded "tool" library or (as here) linked into an already-running
// Python extension module; confirmed with a standalone probe that this
// fires correctly even after the caller (PyTorch) already initialized HIP.
// Must have default visibility despite the rest of this library building
// with -fvisibility=hidden.
namespace {

int amdToolInit(rocprofiler_client_finalize_t, void *) {
  auto &profiler = proton::AmdProfiler::instance();
  rocprofiler_context_id_t ctx{0};
  checkRocprofiler(rocprofiler_create_context(&ctx), "create context");
  rocprofiler_buffer_id_t buf{0};
  checkRocprofiler(
      rocprofiler_create_buffer(ctx, 8 * 1024 * 1024, 2048,
                                ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                &proton::AmdProfiler::bufferCallback, nullptr,
                                &buf),
      "create buffer");
  checkRocprofiler(
      rocprofiler_configure_buffer_tracing_service(
          ctx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buf),
      "configure buffer tracing service");
  checkRocprofiler(
      rocprofiler_configure_buffer_tracing_service(
          ctx, ROCPROFILER_BUFFER_TRACING_MEMORY_COPY, nullptr, 0, buf),
      "configure memory copy buffer tracing service");
  checkRocprofiler(
      rocprofiler_configure_callback_tracing_service(
          ctx, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, nullptr, 0,
          &proton::AmdProfiler::hipApiCallback, nullptr),
      "configure callback tracing service");
  // Registered unconditionally (same as the services above); gated at
  // runtime by AmdProfiler::hardwareCountersEnabled, since which counters
  // (if any) a session wants is only known once profiler.start() runs,
  // long after this one-time process-wide tool init.
  checkRocprofiler(
      rocprofiler_configure_callback_dispatch_counting_service(
          ctx, &proton::AmdProfiler::dispatchCountingCallback, nullptr,
          &proton::AmdProfiler::dispatchCountingRecordCallback, nullptr),
      "configure dispatch counting service");
  // Leave the context stopped: proton::AmdProfiler::doStart()/doStop()
  // start/stop it in step with profiler.start()/finalize() sessions.
  profiler.registerRocprofiler(ctx, buf);

  // PC sampling ("instruction" vendor metric) needs its own context:
  // rocprofiler-sdk documents it and counter collection (configured above
  // on `ctx`) as unable to share one. Attempted unconditionally here, like
  // the services above, regardless of whether any session will ever
  // request "instruction" -- gated at runtime by
  // AmdProfiler::pcSamplingEnabled, same pattern as hardwareCountersEnabled.
  // Must happen here, not lazily later: rocprofiler_create_context()
  // returns ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED (confirmed
  // empirically) once called outside this tool-init window.
  rocprofiler_context_id_t pcCtx{0};
  checkRocprofiler(rocprofiler_create_context(&pcCtx),
                   "create pc sampling context");
  rocprofiler_buffer_id_t pcBuf{0};
  checkRocprofiler(
      rocprofiler_create_buffer(pcCtx, 8 * 1024 * 1024, 2048,
                                ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                &proton::AmdProfiler::pcSamplingBufferCallback,
                                nullptr, &pcBuf),
      "create pc sampling buffer");
  std::vector<rocprofiler_agent_id_t> agents;
  rocprofiler_query_available_agents(
      ROCPROFILER_AGENT_INFO_VERSION_0,
      [](rocprofiler_agent_version_t, const void **agentsArr, size_t numAgents,
         void *data) {
        auto *out = static_cast<std::vector<rocprofiler_agent_id_t> *>(data);
        for (size_t i = 0; i < numAgents; ++i) {
          const auto *agent =
              static_cast<const rocprofiler_agent_v0_t *>(agentsArr[i]);
          if (agent->type == ROCPROFILER_AGENT_TYPE_GPU)
            out->push_back(agent->id);
        }
        return ROCPROFILER_STATUS_SUCCESS;
      },
      sizeof(rocprofiler_agent_v0_t), &agents);
  size_t configuredAgents = 0;
  for (auto agentId : agents) {
    struct ConfigPick {
      bool found = false;
      rocprofiler_pc_sampling_method_t method =
          ROCPROFILER_PC_SAMPLING_METHOD_NONE;
      rocprofiler_pc_sampling_unit_t unit = ROCPROFILER_PC_SAMPLING_UNIT_NONE;
      uint64_t interval = 0;
    } pick;
    // A per-agent query/configure failure here (expected on RDNA, which
    // exposes no PC sampling configuration at all) must not abort
    // configuring the remaining agents or the rest of tool init.
    rocprofiler_query_pc_sampling_agent_configurations(
        agentId,
        [](const rocprofiler_pc_sampling_configuration_t *configs,
           size_t numConfigs, void *data) {
          auto *out = static_cast<ConfigPick *>(data);
          for (size_t i = 0; i < numConfigs; ++i) {
            // Prefer STOCHASTIC: it carries instruction-type and
            // not-issued-reason buckets, matching NVIDIA's PC-sampling
            // stall-reason parity; HOST_TRAP is only a flat sample count.
            if (configs[i].method == ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC) {
              out->found = true;
              out->method = configs[i].method;
              out->unit = configs[i].unit;
              out->interval = configs[i].min_interval;
              break;
            }
            if (!out->found) {
              out->found = true;
              out->method = configs[i].method;
              out->unit = configs[i].unit;
              out->interval = configs[i].min_interval;
            }
          }
          return ROCPROFILER_STATUS_SUCCESS;
        },
        &pick);
    if (!pick.found)
      continue;
    if (rocprofiler_configure_pc_sampling_service(
            pcCtx, agentId, pick.method, pick.unit, pick.interval, pcBuf,
            0) == ROCPROFILER_STATUS_SUCCESS)
      ++configuredAgents;
  }
  profiler.registerPcSampling(pcCtx, pcBuf, configuredAgents > 0);
  return 0;
}

void amdToolFini(void *) {}

} // namespace

extern "C" rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t /*version*/, const char * /*runtime_version*/,
                      uint32_t priority,
                      rocprofiler_client_id_t *client_id) ROCPROFILER_PUBLIC_API;

extern "C" rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t /*version*/, const char * /*runtime_version*/,
                      uint32_t priority, rocprofiler_client_id_t *client_id) {
  // Multiple tools (e.g. an external rocprofv3 wrapping this same process)
  // can register; let any higher-priority tool take over without failing.
  if (priority > 0)
    return nullptr;
  client_id->name = "FlagPrismAmd";
  static auto cfg = rocprofiler_tool_configure_result_t{
      sizeof(rocprofiler_tool_configure_result_t), &amdToolInit, &amdToolFini,
      nullptr};
  return &cfg;
}
