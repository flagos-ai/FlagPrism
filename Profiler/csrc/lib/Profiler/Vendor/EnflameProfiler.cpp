#include "Profiler/Vendor/EnflameProfiler.h"
#include "Context/Context.h"
#include "Profiler/Profiler.h"
#include "Profiler/SdkCleanup.h"
#include <cstdlib>
#include <dlfcn.h>
#if __has_include(<generated_tops_runtime_api_meta.h>)
#include <generated_tops_runtime_api_meta.h>
#define FLAGPRISM_TOPS_RUNTIME_CALLBACK_PARAMS 1
#endif
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tops_runtime.h>
#include <topspti_activity.h>
#include <topspti_callbacks.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace proton {
namespace {
void check(TopsptiResult result, const char *operation) {
  if (result != TOPSPTI_SUCCESS)
    throw std::runtime_error(std::string(operation) +
                             " failed: TOPSPTI status " +
                             std::to_string(static_cast<int>(result)));
}

// The TOPS headers only provide types; libtopspti and libtopsrt are loaded at
// runtime so the profiler builds without a TopsPlatform installation.
struct EnflameTopsptiApi {
  using RegisterCallbacks = TopsptiResult (*)(
      Topspti_BuffersCallbackRequestFunc, Topspti_BuffersCallbackCompleteFunc);
  using ActivityEnable = TopsptiResult (*)(Topspti_ActivityKind);
  using ActivityDisable = TopsptiResult (*)(Topspti_ActivityKind);
  using ActivityFlushAll = TopsptiResult (*)(uint32_t);
  using ActivityGetNextRecord = TopsptiResult (*)(uint8_t *, size_t,
                                                  Topspti_Activity **);
  using ActivityGetNumDroppedRecords = TopsptiResult (*)(size_t *);
  using Subscribe = TopsptiResult (*)(Topspti_SubscriberHandle *,
                                      Topspti_CallbackFunc, void *);
  using Unsubscribe = TopsptiResult (*)(Topspti_SubscriberHandle);
  using EnableDomain = TopsptiResult (*)(uint32_t, Topspti_SubscriberHandle,
                                         Topspti_CallbackDomain);
  using DeviceSynchronize = topsError_t (*)();

  void *library = nullptr;
  void *runtimeLibrary = nullptr;
  RegisterCallbacks registerCallbacks = nullptr;
  ActivityEnable activityEnable = nullptr;
  ActivityDisable activityDisable = nullptr;
  ActivityFlushAll activityFlushAll = nullptr;
  ActivityGetNextRecord activityGetNextRecord = nullptr;
  ActivityGetNumDroppedRecords activityGetNumDroppedRecords = nullptr;
  Subscribe subscribe = nullptr;
  Unsubscribe unsubscribe = nullptr;
  EnableDomain enableDomain = nullptr;
  DeviceSynchronize deviceSynchronize = nullptr;

  // TOPSPTI may still own activity buffers at process teardown and libtopsrt
  // is shared with the Triton launcher, so neither library is dlclose'd.
  bool load() {
    if (!library) {
      library = open("libtopspti.so", "/extras/TOPSPTI/lib64/");
      if (library) {
        registerCallbacks = reinterpret_cast<RegisterCallbacks>(
            dlsym(library, "topsptiActivityRegisterCallbacks"));
        activityEnable = reinterpret_cast<ActivityEnable>(
            dlsym(library, "topsptiActivityEnable"));
        activityDisable = reinterpret_cast<ActivityDisable>(
            dlsym(library, "topsptiActivityDisable"));
        activityFlushAll = reinterpret_cast<ActivityFlushAll>(
            dlsym(library, "topsptiActivityFlushAll"));
        activityGetNextRecord = reinterpret_cast<ActivityGetNextRecord>(
            dlsym(library, "topsptiActivityGetNextRecord"));
        activityGetNumDroppedRecords =
            reinterpret_cast<ActivityGetNumDroppedRecords>(
                dlsym(library, "topsptiActivityGetNumDroppedRecords"));
        subscribe =
            reinterpret_cast<Subscribe>(dlsym(library, "topsptiSubscribe"));
        unsubscribe =
            reinterpret_cast<Unsubscribe>(dlsym(library, "topsptiUnsubscribe"));
        enableDomain = reinterpret_cast<EnableDomain>(
            dlsym(library, "topsptiEnableDomain"));
      }
    }
    if (!runtimeLibrary) {
      runtimeLibrary = open("libtopsrt.so.1", "/lib/");
      if (runtimeLibrary) {
        deviceSynchronize = reinterpret_cast<DeviceSynchronize>(
            dlsym(runtimeLibrary, "topsDeviceSynchronize"));
      }
    }
    return registerCallbacks && activityEnable && activityDisable &&
           activityFlushAll && activityGetNextRecord &&
           activityGetNumDroppedRecords && subscribe && unsubscribe &&
           enableDomain && deviceSynchronize;
  }

private:
  // The bare soname comes first so an already loaded library is reused.
  static void *open(const char *soname, const char *subdir) {
    std::vector<std::string> candidates = {soname};
    for (const char *env : {"TOPS_HOME", "CAPS_PATH"}) {
      const char *root = std::getenv(env);
      if (root && *root) {
        candidates.push_back(std::string(root) + subdir + soname);
      }
    }
    candidates.push_back(std::string("/opt/tops") + subdir + soname);
    for (const auto &candidate : candidates) {
      if (void *handle = dlopen(candidate.c_str(), RTLD_LOCAL | RTLD_LAZY)) {
        return handle;
      }
    }
    return nullptr;
  }
};

EnflameTopsptiApi &topsptiApi() {
  static EnflameTopsptiApi api;
  return api;
}
thread_local std::vector<RuntimeTraceEventKey> activeScopes;
thread_local bool internalFlush = false;
class EnflameProfiler final : public Profiler,
                              public OpInterface,
                              public Singleton<EnflameProfiler> {
public:
  VendorProfileArtifact collect(const SessionProfileMetadata &metadata,
                                const VendorProfilePlan &plan) {
    std::lock_guard<std::mutex> lock(eventsMutex);
    VendorProfileArtifact artifact;
    artifact.backend = metadata.backend;
    artifact.importer = "topspti_activity";
    artifact.requestedMetrics = plan.requested.vendorMetrics;
    for (auto association : events) {
      auto &event = association.runtimeEvent;
      auto it = launches.find(event.correlationId);
      // Activity buffers arrive asynchronously. Attribute each launch to the
      // sessions active at API entry, not at buffer completion/import time.
      if (it == launches.end() ||
          !it->second.sessions.count(metadata.sessionName))
        continue;
      association.metrics["activity.process_id"] =
          it->second.metrics.at("activity.process_id");
      if (it->second.scope.scopeId) {
        event.scopeId = it->second.scope.scopeId;
        association.metrics["activity.scope_name"] = it->second.scope.opName;
      }
      if (association.source == "topspti_runtime" ||
          association.source == "topspti_driver") {
        event.opName = it->second.name;
        association.metrics.insert(it->second.metrics.begin(),
                                   it->second.metrics.end());
      }
      artifact.associations.push_back(std::move(association));
    }
    // Retain events across pause/resume; the next start begins a fresh capture.
    return artifact;
  }

private:
  std::mutex eventsMutex;
  std::vector<VendorMetricAssociation> events;
  const std::vector<Topspti_ActivityKind> kinds = {
      TOPSPTI_ACTIVITY_KIND_KERNEL, TOPSPTI_ACTIVITY_KIND_MEMCPY,
      TOPSPTI_ACTIVITY_KIND_MEMSET, TOPSPTI_ACTIVITY_KIND_RUNTIME,
      TOPSPTI_ACTIVITY_KIND_DRIVER};
  std::vector<Topspti_ActivityKind> enabledKinds;
  std::vector<Topspti_CallbackDomain> enabledDomains;
  struct Launch {
    RuntimeTraceEventKey scope;
    std::string name;
    std::map<std::string, MetricValueType> metrics;
    std::set<std::string> sessions;
  };
  std::unordered_map<uint32_t, Launch> launches;
  Topspti_SubscriberHandle subscriber = nullptr;
  bool ownsSubscriber = false;
  bool subscriptionOwnershipUnknown = false;
  bool enabled = false;
  std::string callbackError;
  void startOp(const Scope &scope) override {
    RuntimeTraceEventKey event;
    event.scopeId = scope.scopeId;
    event.opName = scope.name;
    activeScopes.push_back(std::move(event));
  }
  void stopOp(const Scope &) override {
    if (!activeScopes.empty())
      activeScopes.pop_back();
  }
  static void callback(void *, Topspti_CallbackDomain, Topspti_CallbackId,
                       const void *raw) {
    if (!raw || internalFlush)
      return;
    auto *data = static_cast<const Topspti_CallbackData *>(raw);
    auto &self = instance();
    if (data->callbackSite != TOPSPTI_API_ENTER) {
      // Copy output parameters while the SDK callback owns their lifetime.
      if (!data->functionReturnValue ||
          *static_cast<const topsError_t *>(data->functionReturnValue) !=
              topsSuccess ||
          !data->functionParams)
        return;
      std::lock_guard<std::mutex> lock(self.eventsMutex);
      auto it = self.launches.find(data->correlationId);
      if (it == self.launches.end())
        return;
#if FLAGPRISM_TOPS_RUNTIME_CALLBACK_PARAMS
      auto &m = it->second.metrics;
      auto name = it->second.name;
      if (name == "topsMalloc") {
        auto *p = static_cast<const topsMalloc_params *>(data->functionParams);
        if (p->ptr) {
          m["activity.memory_action"] = std::string("allocate");
          m["activity.memory_space"] = std::string("device");
          m["activity.address"] =
              uint64_t(reinterpret_cast<uintptr_t>(*p->ptr));
          m["activity.allocation_bytes"] = uint64_t(p->size);
        }
      } else if (name == "topsFree") {
        auto *p = static_cast<const topsFree_params *>(data->functionParams);
        m["activity.memory_action"] = std::string("free");
        m["activity.memory_space"] = std::string("device");
        m["activity.address"] = uint64_t(reinterpret_cast<uintptr_t>(p->ptr));
      } else if (name == "topsHostMalloc") {
        auto *p =
            static_cast<const topsHostMalloc_params *>(data->functionParams);
        if (p->ptr) {
          m["activity.memory_action"] = std::string("allocate");
          m["activity.memory_space"] = std::string("host");
          m["activity.address"] =
              uint64_t(reinterpret_cast<uintptr_t>(*p->ptr));
          m["activity.allocation_bytes"] = uint64_t(p->size);
        }
      } else if (name == "topsHostFree") {
        auto *p =
            static_cast<const topsHostFree_params *>(data->functionParams);
        m["activity.memory_action"] = std::string("free");
        m["activity.memory_space"] = std::string("host");
        m["activity.address"] = uint64_t(reinterpret_cast<uintptr_t>(p->ptr));
      }
#endif
      return;
    }
    Launch launch;
    launch.metrics["activity.process_id"] = uint64_t(getpid());
    launch.name = data->functionName ? data->functionName : "unknown_api";
    launch.metrics["activity.context_id"] = uint64_t(data->contextUid);
    if (!activeScopes.empty())
      launch.scope = activeScopes.back();
    {
      // Keep Data alive while copying its identity: unregisterData takes the
      // exclusive lock before a finalized session can destroy these objects.
      std::shared_lock<std::shared_mutex> lock(self.mutex);
      for (auto *data : self.dataSet)
        launch.sessions.insert(data->getPath());
    }
    std::lock_guard<std::mutex> lock(self.eventsMutex);
    self.launches[data->correlationId] = std::move(launch);
  }
  static void request(uint8_t **buffer, size_t *size, size_t *maxRecords) {
    *size = 8 * 1024 * 1024;
    *maxRecords = 0;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer)
      *size = 0;
  }
  static void complete(uint8_t *buffer, size_t, size_t valid) {
    if (!valid) {
      std::free(buffer);
      return;
    }
    auto &self = instance();
    std::lock_guard<std::mutex> lock(self.eventsMutex);
    Topspti_Activity *record = nullptr;
    TopsptiResult result;
    auto &api = topsptiApi();
    while ((result = api.activityGetNextRecord(buffer, valid, &record)) ==
           TOPSPTI_SUCCESS) {
      VendorMetricAssociation association;
      auto &event = association.runtimeEvent;
      auto &m = association.metrics;
      association.state = VendorMetricState::Collected;
      if (record->kind == TOPSPTI_ACTIVITY_KIND_KERNEL) {
        auto *r = reinterpret_cast<Topspti_ActivityKernel *>(record);
        association.source = "topspti_activity";
        event.opName = r->name ? r->name : "enflame_kernel";
        event.startTimeNs = r->start;
        event.endTimeNs = r->end;
        event.deviceId = r->deviceId;
        event.streamId = r->streamId;
        event.correlationId = r->correlationId;
        event.taskId = r->gridId;
        m["activity.kind"] = std::string("kernel");
        m["activity.completed_ns"] = uint64_t(r->completed);
        m["activity.context_id"] = uint64_t(r->contextId);
        m["activity.grid_x"] = int64_t(r->gridX);
        m["activity.grid_y"] = int64_t(r->gridY);
        m["activity.grid_z"] = int64_t(r->gridZ);
        m["activity.block_x"] = int64_t(r->blockX);
        m["activity.block_y"] = int64_t(r->blockY);
        m["activity.block_z"] = int64_t(r->blockZ);
      } else if (record->kind == TOPSPTI_ACTIVITY_KIND_MEMCPY) {
        auto *r = reinterpret_cast<Topspti_ActivityMemcpy *>(record);
        association.source = "topspti_memcpy";
        event.opName = "memcpy";
        event.startTimeNs = r->start;
        event.endTimeNs = r->end;
        event.deviceId = r->deviceId;
        event.streamId = r->streamId;
        event.correlationId = r->correlationId;
        m["activity.kind"] = std::string("memcpy");
        m["activity.bytes"] = uint64_t(r->bytes);
        m["enflame.copy_kind"] = uint64_t(r->copyKind);
        // Translate SDK enum values at the backend boundary, not in the UI.
        const char *direction = "unknown";
        switch (r->copyKind) {
        case TOPSPTI_ACTIVITY_MEMCPY_KIND_HTOD:
          direction = "H2D";
          break;
        case TOPSPTI_ACTIVITY_MEMCPY_KIND_DTOH:
          direction = "D2H";
          break;
        case TOPSPTI_ACTIVITY_MEMCPY_KIND_DTOD:
          direction = "D2D";
          break;
        case TOPSPTI_ACTIVITY_MEMCPY_KIND_HTOH:
          direction = "H2H";
          break;
        case TOPSPTI_ACTIVITY_MEMCPY_KIND_PTOP:
          direction = "P2P";
          break;
        default:
          break;
        }
        m["activity.copy_direction"] = std::string(direction);
        m["enflame.src_kind"] = uint64_t(r->srcKind);
        m["enflame.dst_kind"] = uint64_t(r->dstKind);
        m["enflame.flags"] = uint64_t(r->flags);
        m["activity.context_id"] = uint64_t(r->contextId);
      } else if (record->kind == TOPSPTI_ACTIVITY_KIND_MEMSET) {
        auto *r = reinterpret_cast<Topspti_ActivityMemset *>(record);
        association.source = "topspti_memset";
        event.opName = "memset";
        event.startTimeNs = r->start;
        event.endTimeNs = r->end;
        event.deviceId = r->deviceId;
        event.streamId = r->streamId;
        event.correlationId = r->correlationId;
        m["activity.kind"] = std::string("memset");
        m["activity.bytes"] = uint64_t(r->bytes);
        m["enflame.value"] = uint64_t(r->value);
        m["enflame.memory_kind"] = uint64_t(r->memoryKind);
        m["enflame.flags"] = uint64_t(r->flags);
        m["activity.context_id"] = uint64_t(r->contextId);
      } else if (record->kind == TOPSPTI_ACTIVITY_KIND_RUNTIME ||
                 record->kind == TOPSPTI_ACTIVITY_KIND_DRIVER) {
        auto *r = reinterpret_cast<Topspti_ActivityAPI *>(record);
        const bool runtime = record->kind == TOPSPTI_ACTIVITY_KIND_RUNTIME;
        association.source = runtime ? "topspti_runtime" : "topspti_driver";
        event.startTimeNs = r->start;
        event.endTimeNs = r->end;
        event.correlationId = r->correlationId;
        m["activity.kind"] = std::string(runtime ? "runtime" : "driver");
        m["activity.unknown_fields"] =
            std::string("device_id,stream_id,task_id");
        m["activity.process_id"] = uint64_t(r->processId);
        m["activity.thread_id"] = uint64_t(r->threadId);
        m["enflame.callback_id"] = uint64_t(r->cbid);
        m["enflame.return_value"] = uint64_t(r->returnValue);
        if (runtime)
          m["activity.api_success"] = uint64_t(r->returnValue == topsSuccess);
      } else {
        continue;
      }
      if (!event.startTimeNs || event.endTimeNs < event.startTimeNs) {
        // Preserve the observed activity; reports keep untimed records without
        // using them in timing statistics or synthesizing timestamps.
        association.note = "TOPSPTI activity has unknown or invalid timestamps";
      }
      self.events.push_back(std::move(association));
    }
    if (result != TOPSPTI_ERROR_MAX_LIMIT_REACHED)
      self.callbackError =
          "TOPSPTI could not decode activity buffer: " + std::to_string(result);
    std::free(buffer);
  }
  void doStart() override {
    // Profiler::started is a public session state, not evidence that an SDK
    // handle from a previous failed stop was released. Retry before acquiring.
    if (subscriber || !enabledKinds.empty())
      doStop();
    {
      std::lock_guard<std::mutex> lock(eventsMutex);
      events.clear();
      launches.clear();
      callbackError.clear();
    }
    auto &api = topsptiApi();
    if (!api.load())
      throw std::runtime_error(
          "failed to load TOPSPTI from libtopspti.so and libtopsrt.so.1");
    enabledKinds.reserve(kinds.size());
    enabledDomains.reserve(2);
    try {
      check(api.subscribe(&subscriber, callback, nullptr),
            "subscribe callbacks");
      ownsSubscriber = true;
      // Activity handlers are process-global: acquire the exclusive subscriber
      // before registering ours, so a rejected start cannot mutate another
      // collector's handlers. Registration failure still releases our handle.
      check(api.registerCallbacks(request, complete),
            "register activity callbacks");
      check(api.enableDomain(1, subscriber, TOPSPTI_CB_DOMAIN_RUNTIME_API),
            "enable runtime callbacks");
      enabledDomains.push_back(TOPSPTI_CB_DOMAIN_RUNTIME_API);
      check(api.enableDomain(1, subscriber, TOPSPTI_CB_DOMAIN_DRIVER_API),
            "enable driver callbacks");
      enabledDomains.push_back(TOPSPTI_CB_DOMAIN_DRIVER_API);
      for (auto kind : kinds) {
        check(api.activityEnable(kind), "enable detailed activity");
        enabledKinds.push_back(kind);
      }
      enabled = true;
    } catch (...) {
      if (subscriber && !ownsSubscriber)
        subscriptionOwnershipUnknown = true;
      SdkCleanup cleanup(std::current_exception());
      cleanup.attempt([&] { doStop(); });
      cleanup.rethrow();
    }
  }
  void doFlush() override {
    if (!enabled)
      return;
    auto &api = topsptiApi();
    // Do not attribute profiler-induced synchronization to user code.
    struct FlushGuard {
      FlushGuard() { internalFlush = true; }
      ~FlushGuard() { internalFlush = false; }
    } guard;
    if (api.deviceSynchronize() != topsSuccess)
      throw std::runtime_error(
          "topsDeviceSynchronize failed during TOPSPTI flush");
    check(api.activityFlushAll(TOPSPTI_ACTIVITY_FLAG_FLUSH_FORCED),
          "flush activities");
    size_t dropped = 0;
    check(api.activityGetNumDroppedRecords(&dropped), "get dropped activities");
    std::lock_guard<std::mutex> lock(eventsMutex);
    if (dropped)
      throw std::runtime_error("TOPSPTI dropped " + std::to_string(dropped) +
                               " records");
    if (!callbackError.empty())
      throw std::runtime_error(callbackError);
  }
  void doStop() override {
    auto &api = topsptiApi();
    if (subscriptionOwnershipUnknown)
      throw std::runtime_error(
          "TOPSPTI subscribe failed with an unverified handle; subscription "
          "ownership is unknown. Refusing cleanup or a new capture; use a "
          "fresh "
          "process after resolving the external collector.");
    enabled = false;
    SdkCleanup cleanup;
    for (auto it = enabledKinds.begin(); it != enabledKinds.end();) {
      if (cleanup.attempt([&] {
            check(api.activityDisable(*it), "disable detailed activity");
          }))
        it = enabledKinds.erase(it);
      else
        ++it;
    }
    for (auto it = enabledDomains.begin(); it != enabledDomains.end();) {
      if (cleanup.attempt([&] {
            check(api.enableDomain(0, subscriber, *it),
                  "disable callback domain");
          }))
        it = enabledDomains.erase(it);
      else
        ++it;
    }
    if (subscriber && cleanup.attempt([&] {
          check(api.unsubscribe(subscriber), "unsubscribe callbacks");
        })) {
      subscriber = nullptr;
      ownsSubscriber = false;
      // TOPSPTI unsubscribe guarantees this subscriber receives no callbacks.
      // A failed domain disable therefore has no live subscription to retry.
      enabledDomains.clear();
    }
    cleanup.rethrow();
  }
};
class EnflameImporter final : public VendorMetricsImporter {
public:
  std::string getName() const override { return "topspti_activity"; }
  VendorProfileArtifact import(const SessionProfileMetadata &metadata,
                               const VendorProfilePlan &plan) const override {
    return EnflameProfiler::instance().collect(metadata, plan);
  }
};
} // namespace
VendorProfilePlan
EnflameAdapter::makePlan(const VendorProfileOptions &options) const {
  VendorProfilePlan plan;
  plan.requested = options;
  plan.runtimeBaseEnabled = options.runtimeBaseEnabled;
  for (const auto &metric : options.vendorMetrics) {
    if (metric.required)
      throw std::runtime_error(
          "Enflame TOPSPTI hardware counter unsupported: " + metric.name);
    plan.disabledVendorMetrics.push_back(metric.name);
    plan.degradeReasons.push_back("unsupported hardware counter: " +
                                  metric.name);
  }
  return plan;
}
Profiler *EnflameAdapter::getRuntimeProfiler() const {
  return &EnflameProfiler::instance();
}
std::unique_ptr<VendorMetricsImporter> EnflameAdapter::createImporter() const {
  return std::make_unique<EnflameImporter>();
}
} // namespace proton
