#ifndef FLAGPRISM_AMD_PROFILER_H
#define FLAGPRISM_AMD_PROFILER_H
#include "Profiler/Vendor/Adapter.h"
#include "Utility/Singleton.h"
namespace proton {
// Standard ROCm backend (Radeon/Instinct, e.g. W7900/R9700/MI308), as
// opposed to HcuAdapter which targets Hygon's DTK-flavored HIP runtime. The
// two share RocTracer's record layout but disagree on how a kernel-dispatch
// activity is identified and on whether activity device ids already match
// HIP ordinals; see AmdProfiler.cpp.
class AmdAdapter final : public VendorAdapter, public Singleton<AmdAdapter> {
public:
  std::string getName() const override { return "amd"; }
  DeviceType getDeviceType() const override { return DeviceType::HIP; }
  std::vector<std::string> getSupportedVendorMetrics() const override {
    return {"launch_stats", "resource_usage", "kernel_duration",
            "theoretical_occupancy"};
  }
  VendorProfilePlan makePlan(const VendorProfileOptions &) const override;
  Profiler *getRuntimeProfiler() const override;
  void configureRuntimeProfiler(const std::string &,
                                const VendorProfilePlan &) const override;
  std::unique_ptr<VendorMetricsImporter> createImporter() const override;
};
} // namespace proton
#endif
