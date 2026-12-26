#ifndef FLAGPRISM_AMD_PROFILER_H
#define FLAGPRISM_AMD_PROFILER_H
#include "Profiler/Vendor/Adapter.h"
#include "Utility/Singleton.h"
namespace proton {
// Standard ROCm backend (Radeon/Instinct, e.g. W7900/R9700/MI308), as
// opposed to HcuAdapter which targets Hygon's DTK-flavored HIP runtime.
//
// Built on rocprofiler-sdk (the library behind the `rocprofv3` CLI), not
// RocTracer: on real AMD hardware/driver builds, RocTracer kernel-dispatch
// activity records were observed to carry correlation_id=0 regardless of
// enable order, HIP_API callback scope, or RocTracer's external-correlation
// push/pop, silently discarding every kernel's device-side metrics
// (collect() look up by correlation id). rocprofiler-sdk's callback-tracing
// (HIP_RUNTIME_API) and buffer-tracing (KERNEL_DISPATCH) records were
// confirmed, via a standalone probe, to share the same
// correlation_id.internal numbering for the same launch, which is what
// AmdProfiler.cpp relies on. See AmdProfiler.cpp for the full design.
class AmdAdapter final : public VendorAdapter, public Singleton<AmdAdapter> {
public:
  std::string getName() const override { return "amd"; }
  DeviceType getDeviceType() const override { return DeviceType::HIP; }
  std::vector<std::string> getSupportedVendorMetrics() const override {
    return {"launch_stats", "resource_usage", "kernel_duration",
            "theoretical_occupancy", "hardware_counters", "instruction"};
  }
  VendorProfilePlan makePlan(const VendorProfileOptions &) const override;
  Profiler *getRuntimeProfiler() const override;
  void configureRuntimeProfiler(const std::string &,
                                const VendorProfilePlan &) const override;
  std::unique_ptr<VendorMetricsImporter> createImporter() const override;
};
} // namespace proton
#endif
