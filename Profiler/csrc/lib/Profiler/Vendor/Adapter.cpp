#ifdef FLAGPRISM_BACKEND_HCU
#include "Profiler/Vendor/HcuProfiler.h"
#endif
#ifdef FLAGPRISM_BACKEND_AMD
#include "Profiler/Vendor/AmdProfiler.h"
#endif
#ifdef FLAGPRISM_BACKEND_ENFLAME
#include "Profiler/Vendor/EnflameProfiler.h"
#endif
#include "Profiler/Vendor/Adapter.h"
// FlagPrism：register native MCPTI collection.
#if defined(FLAGPRISM_BACKEND_METAX) || defined(FLAGPRISM_HAS_METAX)
#include "Profiler/Vendor/MetaxProfiler.h"
#endif
// FlagPrism end

#ifdef FLAGPRISM_PROFILER_ASCEND
#include "Profiler/Vendor/CannAdapter.h"
#endif
#ifdef FLAGPRISM_PROFILER_TIANSHU
#include "Profiler/Vendor/TianshuAdapter.h"
#endif
#ifdef FLAGPRISM_PROFILER_MTHREADS
#include "Profiler/Vendor/MthreadsAdapter.h"
#endif
#ifdef FLAGPRISM_PROFILER_NVIDIA
#include "Profiler/Vendor/NvidiaAdapter.h"
#endif
#include "Utility/String.h"

namespace proton {

const VendorAdapter *VendorAdapterRegistry::find(const std::string &name) {
  auto lower = toLower(name);
#ifdef FLAGPRISM_BACKEND_HCU
  if (lower == "hcu" || lower == "hygon")
    return &HcuAdapter::instance();
#endif
#ifdef FLAGPRISM_BACKEND_AMD
  // FlagPrism: keep this distinct from the legacy "roctracer" profiler name
  // (handled outside VendorAdapterRegistry) so existing callers of that path
  // are unaffected.
  if (lower == "amd")
    return &AmdAdapter::instance();
#endif
  // FlagPrism：accept Triton and vendor spellings.
#if defined(FLAGPRISM_BACKEND_METAX) || defined(FLAGPRISM_HAS_METAX)
  if (lower == "metax" || lower == "maca")
    return &MetaxAdapter::instance();
#endif
  // FlagPrism end
#ifdef FLAGPRISM_BACKEND_ENFLAME
  if (lower == "enflame" || lower == "gcu" || lower == "tops")
    return &EnflameAdapter::instance();
#endif
#ifdef FLAGPRISM_PROFILER_ASCEND
  if (lower == "cann" || lower == "ascend" || lower == "npu") {
    return &CannAdapter::instance();
  }
#endif
#ifdef FLAGPRISM_PROFILER_TIANSHU
  if (lower == "tianshu" || lower == "corex" || lower == "iluvatar") {
    return &TianshuAdapter::instance();
  }
#endif
#ifdef FLAGPRISM_PROFILER_MTHREADS
  if (lower == "mthreads" || lower == "musa") {
    // FlagPrism: keep the MThreads adapter registered in mthreads-only builds.
    return &MthreadsAdapter::instance();
  }
#endif
#ifdef FLAGPRISM_PROFILER_NVIDIA
  // FlagPrism: expose NVIDIA under an explicit vendor name while retaining
  // the existing "cupti" profiler entry point for compatibility.
  if (lower == "nvidia" || lower == "cuda") {
    return &NvidiaAdapter::instance();
  }
#endif
  return nullptr;
}

std::vector<std::string> VendorAdapterRegistry::names() {
  std::vector<std::string> result;
#ifdef FLAGPRISM_BACKEND_HCU
  result.push_back("hcu");
#endif
#ifdef FLAGPRISM_BACKEND_AMD
  result.push_back("amd");
#endif
  // FlagPrism：publish the compiled vendor.
#if defined(FLAGPRISM_BACKEND_METAX) || defined(FLAGPRISM_HAS_METAX)
  result.push_back("metax");
#endif
  // FlagPrism end
#ifdef FLAGPRISM_BACKEND_ENFLAME
  result.push_back("enflame");
#endif
#ifdef FLAGPRISM_PROFILER_ASCEND
  result.push_back("cann");
#endif
#ifdef FLAGPRISM_PROFILER_TIANSHU
  result.push_back("tianshu");
#endif
#ifdef FLAGPRISM_PROFILER_MTHREADS
  result.push_back("mthreads");
#endif
#ifdef FLAGPRISM_PROFILER_NVIDIA
  result.push_back("nvidia");
#endif
  return result;
}

} // namespace proton
