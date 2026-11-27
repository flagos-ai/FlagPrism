#include "Debugger/Runtime/TransferEngine.h"
#include "BackendAdapter.h"
#if FLAGTREE_DEBUGGER_HAS_HIP_RUNTIME
#include <hip/hip_runtime_api.h>
#endif
// FlagPrism：use the native MACA runtime rather than CUDA symbols.
#if FLAGTREE_DEBUGGER_HAS_MACA_RUNTIME
#include <mcr/mc_runtime_api.h>
#endif
// FlagPrism end

#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
#include "acl/acl.h"
#include "acl/acl_rt.h"
#endif
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
#include "musa.h"
#endif

#if FLAGTREE_DEBUGGER_HAS_ENFLAME_RUNTIME
#include "tops_runtime.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlir {
namespace flagtree {
namespace debugger {
namespace {

const char *getDriverKindName(TransferDriverKind driverKind) {
  switch (driverKind) {
  case TransferDriverKind::HIP:
    return "hip";
  case TransferDriverKind::TOPS:
    return "tops";
  case TransferDriverKind::HOST:
    return "host";
  case TransferDriverKind::CANN:
    return "cann";
  case TransferDriverKind::COREX:
    return "corex";
  case TransferDriverKind::MUSA:
    return "musa";
  case TransferDriverKind::CUDA:
    return "cuda";
  case TransferDriverKind::MACA:
    return "maca";
  }
  return "unknown";
}

uint64_t resolveStreamHandle(const DebugLaunchContext &ctx,
                             const TransferEngineOptions &options) {
  return ctx.streamHandle != 0 ? ctx.streamHandle : options.streamHandle;
}

uint64_t saturatingMul(uint64_t lhs, uint64_t rhs) {
  if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs)
    return std::numeric_limits<uint64_t>::max();
  return lhs * rhs;
}

uint32_t saturatingU32(uint64_t value) {
  return static_cast<uint32_t>(
      std::min<uint64_t>(value, std::numeric_limits<uint32_t>::max()));
}

[[noreturn]] void failRuntime(const std::string &message) {
  std::fprintf(stderr, "FlagPrism debugger runtime fatal error: %s\n",
               message.c_str());
  std::abort();
}

[[noreturn]] void
throwUnavailableBackend(const RuntimeBackendAdapter &adapter) {
  failRuntime(std::string("runtime backend adapter '") + adapter.name() +
              "' is not available in this build");
}

#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
[[noreturn]] void throwAclError(const char *call, int errorCode) {
  std::string message =
      std::string(call) + " failed with aclError=" + std::to_string(errorCode);
  if (const char *recent = aclGetRecentErrMsg(); recent && recent[0] != '\0') {
    message += ", recent_err=\"";
    message += recent;
    message += "\"";
  }
  throw std::runtime_error(message);
}

void checkAcl(aclError error, const char *call) {
  if (error != ACL_SUCCESS) {
    throwAclError(call, error);
  }
}

aclrtStream toAclrtStream(uint64_t streamHandle) {
  return reinterpret_cast<aclrtStream>(streamHandle);
}

void requireCannEager(uint64_t streamHandle) {
  aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI model = nullptr;
  checkAcl(aclmdlRICaptureGetInfo(toAclrtStream(streamHandle), &status, &model),
           "aclmdlRICaptureGetInfo (before debugger allocation)");
  if (status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    throw std::runtime_error(
        "FlagPrism Ascend detailed profiling supports eager launches only; "
        "NPU graph capture is unsupported (SDK capture status=" +
        std::to_string(static_cast<int>(status)) + ")");
}
#endif

// FlagPrism：keep the MACA implementation separate from other vendors.
#include "HipAdapter.inc"
#include "MacaAdapter.inc"
// FlagPrism end

class HostRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  TransferDriverKind driverKind() const override {
    return TransferDriverKind::HOST;
  }

  const char *name() const override { return "host"; }

  bool isAvailable() const override { return true; }

  void *allocateDevice(size_t bytes) override { return std::malloc(bytes); }

  void freeDevice(void *ptr) override { std::free(ptr); }

  void *allocateHost(size_t bytes) override { return std::malloc(bytes); }

  void freeHost(void *ptr) override { std::free(ptr); }

  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t streamHandle) override {
    (void)streamHandle;
    if (!ptr || bytes == 0) {
      return;
    }
    std::memset(ptr, value, bytes);
  }

  void copyHostToDevice(void *deviceDst, const void *hostSrc, size_t bytes,
                        uint64_t streamHandle) override {
    (void)streamHandle;
    if (!deviceDst || !hostSrc || bytes == 0) {
      return;
    }
    std::memcpy(deviceDst, hostSrc, bytes);
  }

  void copyDeviceToHost(void *hostDst, const void *deviceSrc, size_t bytes,
                        uint64_t streamHandle) override {
    (void)streamHandle;
    if (!hostDst || !deviceSrc || bytes == 0) {
      return;
    }
    std::memcpy(hostDst, deviceSrc, bytes);
  }

  void synchronize(uint64_t streamHandle) override { (void)streamHandle; }
};

#if FLAGTREE_DEBUGGER_HAS_ENFLAME_RUNTIME
class EnflameRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  // The TOPS headers only provide types; libtopsrt is loaded at runtime so
  // the debugger builds without a TopsPlatform installation.
  EnflameRuntimeBackendAdapter() { load(); }

  TransferDriverKind driverKind() const override {
    return TransferDriverKind::TOPS;
  }
  const char *name() const override { return "tops"; }
  bool isAvailable() const override {
    int count = 0;
    return loaded_ && getDeviceCount_(&count) == topsSuccess && count > 0;
  }
  void setDevice(uint32_t deviceId) override {
    require("topsSetDevice");
    check(setDevice_(static_cast<int>(deviceId)), "topsSetDevice");
  }
  void *allocateDevice(size_t bytes) override {
    require("topsMalloc");
    void *ptr = nullptr;
    check(malloc_(&ptr, bytes), "topsMalloc");
    return ptr;
  }
  void freeDevice(void *ptr) override {
    require("topsFree");
    if (ptr)
      check(free_(ptr), "topsFree");
  }
  void *allocateHost(size_t bytes) override {
    require("topsHostMalloc");
    void *ptr = nullptr;
    check(hostMalloc_(&ptr, bytes, topsHostMallocDefault), "topsHostMalloc");
    return ptr;
  }
  void freeHost(void *ptr) override {
    require("topsHostFree");
    if (ptr)
      check(hostFree_(ptr), "topsHostFree");
  }
  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t stream) override {
    require("topsMemset");
    if (stream)
      check(memsetAsync_(ptr, value, bytes, toStream(stream)),
            "topsMemsetAsync");
    else
      check(memset_(ptr, value, bytes), "topsMemset");
  }
  void copyHostToDevice(void *dst, const void *src, size_t bytes,
                        uint64_t stream) override {
    copy(dst, src, bytes, topsMemcpyHostToDevice, stream);
  }
  void copyDeviceToHost(void *dst, const void *src, size_t bytes,
                        uint64_t stream) override {
    copy(dst, src, bytes, topsMemcpyDeviceToHost, stream);
  }
  void synchronize(uint64_t stream) override {
    require("topsStreamSynchronize");
    check(streamSynchronize_(toStream(stream)), "topsStreamSynchronize");
  }

  void requireEager(uint64_t stream) const override {
    if (!streamIsCapturing_)
      failRuntime("TOPS runtime cannot verify stream capture state");
    int status = 0;
    check(streamIsCapturing_(toStream(stream), &status),
          "topsStreamIsCapturing (before debugger allocation)");
    if (status != 0)
      failRuntime(
          "Enflame debugger requires an eager launch; TOPS capture status=" +
          std::to_string(status));
  }

private:
  using GetDeviceCount = topsError_t (*)(int *);
  using SetDevice = topsError_t (*)(int);
  using Malloc = topsError_t (*)(void **, size_t);
  using Free = topsError_t (*)(void *);
  using HostMalloc = topsError_t (*)(void **, size_t, unsigned int);
  using HostFree = topsError_t (*)(void *);
  using Memset = topsError_t (*)(void *, int, size_t);
  using MemsetAsync = topsError_t (*)(void *, int, size_t, topsStream_t);
  using Memcpy = topsError_t (*)(void *, const void *, size_t, topsMemcpyKind);
  using MemcpyAsync = topsError_t (*)(void *, const void *, size_t,
                                      topsMemcpyKind, topsStream_t);
  using StreamSynchronize = topsError_t (*)(topsStream_t);
  // Capture status is an int-sized SDK enum. The bundled headers predate
  // this optional query; resolve it from the same runtime as memory transfers.
  using StreamIsCapturing = topsError_t (*)(topsStream_t, int *);
  using GetErrorString = const char *(*)(topsError_t);

  template <typename Function>
  Function loadSymbol(std::initializer_list<const char *> names) {
    if (!library_) {
      return nullptr;
    }
    for (const char *name : names) {
      if (void *symbol = dlsym(library_, name)) {
        return reinterpret_cast<Function>(symbol);
      }
    }
    return nullptr;
  }

  // libtopsrt holds process-wide device state shared with the Triton
  // launcher, so it is intentionally never dlclose'd.
  void load() {
    // The bare soname comes first so an already loaded runtime is reused.
    std::vector<std::string> candidates = {"libtopsrt.so.1"};
    for (const char *env : {"TOPS_HOME", "CAPS_PATH"}) {
      const char *root = std::getenv(env);
      if (root && *root) {
        candidates.push_back(std::string(root) + "/lib/libtopsrt.so.1");
      }
    }
    candidates.emplace_back("/opt/tops/lib/libtopsrt.so.1");

    for (const auto &candidate : candidates) {
      library_ = dlopen(candidate.c_str(), RTLD_LOCAL | RTLD_LAZY);
      if (library_) {
        loadedFrom_ = candidate;
        break;
      }
    }
    if (!library_) {
      return;
    }

    getDeviceCount_ = loadSymbol<GetDeviceCount>({"topsGetDeviceCount"});
    setDevice_ = loadSymbol<SetDevice>({"topsSetDevice"});
    malloc_ = loadSymbol<Malloc>({"topsMalloc"});
    free_ = loadSymbol<Free>({"topsFree"});
    // TopsPlatform >= 1.10 only exports topsHostAlloc; 1.9 only exports
    // topsHostMalloc. Both share the same signature.
    hostMalloc_ = loadSymbol<HostMalloc>({"topsHostAlloc", "topsHostMalloc"});
    hostFree_ = loadSymbol<HostFree>({"topsHostFree"});
    memset_ = loadSymbol<Memset>({"topsMemset"});
    memsetAsync_ = loadSymbol<MemsetAsync>({"topsMemsetAsync"});
    memcpy_ = loadSymbol<Memcpy>({"topsMemcpy"});
    memcpyAsync_ = loadSymbol<MemcpyAsync>({"topsMemcpyAsync"});
    streamSynchronize_ =
        loadSymbol<StreamSynchronize>({"topsStreamSynchronize"});
    getErrorString_ = loadSymbol<GetErrorString>({"topsGetErrorString"});
    streamIsCapturing_ =
        loadSymbol<StreamIsCapturing>({"topsStreamIsCapturing"});

    loaded_ = getDeviceCount_ && setDevice_ && malloc_ && free_ &&
              hostMalloc_ && hostFree_ && memset_ && memsetAsync_ && memcpy_ &&
              memcpyAsync_ && streamSynchronize_;
  }

  void require(const char *call) const {
    if (!loaded_) {
      failRuntime(std::string("TOPS runtime unavailable for ") + call +
                  ": libtopsrt.so.1 could not be loaded or is incomplete");
    }
  }

  static topsStream_t toStream(uint64_t stream) {
    return reinterpret_cast<topsStream_t>(stream);
  }

  void check(topsError_t result, const char *call) const {
    if (result != topsSuccess)
      failRuntime(std::string(call) + " failed with topsError=" +
                  std::to_string(static_cast<int>(result)) + ": " +
                  (getErrorString_ ? getErrorString_(result) : "unknown") +
                  " (library=" + loadedFrom_ + ")");
  }

  void copy(void *dst, const void *src, size_t bytes, topsMemcpyKind kind,
            uint64_t stream) {
    require("topsMemcpy");
    if (stream)
      check(memcpyAsync_(dst, src, bytes, kind, toStream(stream)),
            "topsMemcpyAsync");
    else
      check(memcpy_(dst, src, bytes, kind), "topsMemcpy");
  }

  void *library_ = nullptr;
  std::string loadedFrom_;
  bool loaded_ = false;
  GetDeviceCount getDeviceCount_ = nullptr;
  SetDevice setDevice_ = nullptr;
  Malloc malloc_ = nullptr;
  Free free_ = nullptr;
  HostMalloc hostMalloc_ = nullptr;
  HostFree hostFree_ = nullptr;
  Memset memset_ = nullptr;
  MemsetAsync memsetAsync_ = nullptr;
  Memcpy memcpy_ = nullptr;
  MemcpyAsync memcpyAsync_ = nullptr;
  StreamSynchronize streamSynchronize_ = nullptr;
  StreamIsCapturing streamIsCapturing_ = nullptr;
  GetErrorString getErrorString_ = nullptr;
};
#endif

class CannRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  TransferDriverKind driverKind() const override {
    return TransferDriverKind::CANN;
  }

  const char *name() const override { return "cann"; }

  bool isAvailable() const override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    return true;
#else
    return false;
#endif
  }

  void *allocateDevice(size_t bytes) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    void *ptr = nullptr;
    checkAcl(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST),
             "aclrtMalloc");
    return ptr;
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeDevice(void *ptr) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (!ptr) {
      return;
    }
    checkAcl(aclrtFree(ptr), "aclrtFree");
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void *allocateHost(size_t bytes) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    void *ptr = nullptr;
    checkAcl(aclrtMallocHost(&ptr, bytes), "aclrtMallocHost");
    return ptr;
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeHost(void *ptr) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (!ptr) {
      return;
    }
    checkAcl(aclrtFreeHost(ptr), "aclrtFreeHost");
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (!ptr || bytes == 0) {
      return;
    }
    if (streamHandle != 0) {
      checkAcl(aclrtMemsetAsync(ptr, bytes, value, bytes,
                                toAclrtStream(streamHandle)),
               "aclrtMemsetAsync");
      return;
    }
    checkAcl(aclrtMemset(ptr, bytes, value, bytes), "aclrtMemset");
#else
    (void)ptr;
    (void)value;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyHostToDevice(void *deviceDst, const void *hostSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (!deviceDst || !hostSrc || bytes == 0) {
      return;
    }
    if (streamHandle != 0) {
      checkAcl(aclrtMemcpyAsync(deviceDst, bytes, hostSrc, bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE,
                                toAclrtStream(streamHandle)),
               "aclrtMemcpyAsync(H2D)");
      return;
    }
    checkAcl(aclrtMemcpy(deviceDst, bytes, hostSrc, bytes,
                         ACL_MEMCPY_HOST_TO_DEVICE),
             "aclrtMemcpy(H2D)");
#else
    (void)deviceDst;
    (void)hostSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyDeviceToHost(void *hostDst, const void *deviceSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (!hostDst || !deviceSrc || bytes == 0) {
      return;
    }
    if (streamHandle != 0) {
      checkAcl(aclrtMemcpyAsync(hostDst, bytes, deviceSrc, bytes,
                                ACL_MEMCPY_DEVICE_TO_HOST,
                                toAclrtStream(streamHandle)),
               "aclrtMemcpyAsync(D2H)");
      return;
    }
    checkAcl(aclrtMemcpy(hostDst, bytes, deviceSrc, bytes,
                         ACL_MEMCPY_DEVICE_TO_HOST),
             "aclrtMemcpy(D2H)");
#else
    (void)hostDst;
    (void)deviceSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void synchronize(uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (streamHandle == 0) {
      return;
    }
    checkAcl(aclrtSynchronizeStream(toAclrtStream(streamHandle)),
             "aclrtSynchronizeStream");
#else
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }
};

class MusaRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  ~MusaRuntimeBackendAdapter() override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    releaseRetainedPrimaryContext();
#endif
  }

  TransferDriverKind driverKind() const override {
    return TransferDriverKind::MUSA;
  }

  const char *name() const override { return "musa"; }

  bool isAvailable() const override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    return true;
#else
    return false;
#endif
  }

  void setDevice(uint32_t deviceId) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    checkMusa(muInit(0), "muInit");
    MUcontext currentContext = nullptr;
    checkMusa(muCtxGetCurrent(&currentContext), "muCtxGetCurrent");
    if (currentContext) {
      MUdevice currentDevice = 0;
      checkMusa(muCtxGetDevice(&currentDevice), "muCtxGetDevice");
      if (currentDevice == static_cast<MUdevice>(deviceId)) {
        if (retainedPrimaryDevice_ >= 0 &&
            retainedPrimaryDevice_ != static_cast<int>(deviceId)) {
          releaseRetainedPrimaryContext();
        }
        return;
      }
    }

    if (retainedPrimaryDevice_ == static_cast<int>(deviceId) &&
        retainedPrimaryContext_) {
      checkMusa(muCtxSetCurrent(retainedPrimaryContext_), "muCtxSetCurrent");
      return;
    }

    MUdevice device = 0;
    checkMusa(muDeviceGet(&device, static_cast<int>(deviceId)), "muDeviceGet");
    MUcontext primaryContext = nullptr;
    checkMusa(muDevicePrimaryCtxRetain(&primaryContext, device),
              "muDevicePrimaryCtxRetain");
    const MUresult setResult = muCtxSetCurrent(primaryContext);
    if (setResult != MUSA_SUCCESS) {
      (void)muDevicePrimaryCtxRelease(device);
      throwMusaError("muCtxSetCurrent", setResult);
    }
    releaseRetainedPrimaryContext();
    retainedPrimaryDevice_ = static_cast<int>(deviceId);
    retainedPrimaryContext_ = primaryContext;
#else
    (void)deviceId;
    throwUnavailableBackend(*this);
#endif
  }

  void ensureContext() {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    checkMusa(muInit(0), "muInit");
    MUcontext context = nullptr;
    checkMusa(muCtxGetCurrent(&context), "muCtxGetCurrent");
    if (!context) {
      setDevice(0);
    }
#endif
  }

  void *allocateDevice(size_t bytes) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    ensureContext();
    MUdeviceptr ptr = 0;
    checkMusa(muMemAlloc(&ptr, bytes), "muMemAlloc");
    return reinterpret_cast<void *>(static_cast<uintptr_t>(ptr));
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeDevice(void *ptr) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (ptr) {
      checkMusa(muMemFree(reinterpret_cast<MUdeviceptr>(ptr)), "muMemFree");
    }
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void *allocateHost(size_t bytes) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    ensureContext();
    void *ptr = nullptr;
    checkMusa(muMemAllocHost(&ptr, bytes), "muMemAllocHost");
    return ptr;
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeHost(void *ptr) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (ptr) {
      checkMusa(muMemFreeHost(ptr), "muMemFreeHost");
    }
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (!ptr || bytes == 0) {
      return;
    }
    const auto devicePtr = reinterpret_cast<MUdeviceptr>(ptr);
    if (streamHandle != 0) {
      checkMusa(muMemsetD8Async(devicePtr, static_cast<unsigned char>(value),
                                bytes,
                                reinterpret_cast<MUstream>(streamHandle)),
                "muMemsetD8Async");
    } else {
      checkMusa(muMemsetD8(devicePtr, static_cast<unsigned char>(value), bytes),
                "muMemsetD8");
    }
#else
    (void)ptr;
    (void)value;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyHostToDevice(void *deviceDst, const void *hostSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (!deviceDst || !hostSrc || bytes == 0) {
      return;
    }
    const auto devicePtr = reinterpret_cast<MUdeviceptr>(deviceDst);
    if (streamHandle != 0) {
      checkMusa(muMemcpyHtoDAsync(devicePtr, hostSrc, bytes,
                                  reinterpret_cast<MUstream>(streamHandle)),
                "muMemcpyHtoDAsync");
    } else {
      checkMusa(muMemcpyHtoD(devicePtr, hostSrc, bytes), "muMemcpyHtoD");
    }
#else
    (void)deviceDst;
    (void)hostSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyDeviceToHost(void *hostDst, const void *deviceSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (!hostDst || !deviceSrc || bytes == 0) {
      return;
    }
    const auto devicePtr = reinterpret_cast<MUdeviceptr>(deviceSrc);
    if (streamHandle != 0) {
      checkMusa(muMemcpyDtoHAsync(hostDst, devicePtr, bytes,
                                  reinterpret_cast<MUstream>(streamHandle)),
                "muMemcpyDtoHAsync");
    } else {
      checkMusa(muMemcpyDtoH(hostDst, devicePtr, bytes), "muMemcpyDtoH");
    }
#else
    (void)hostDst;
    (void)deviceSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void synchronize(uint64_t streamHandle) override {
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
    if (streamHandle != 0) {
      checkMusa(muStreamSynchronize(reinterpret_cast<MUstream>(streamHandle)),
                "muStreamSynchronize");
    } else {
      checkMusa(muCtxSynchronize(), "muCtxSynchronize");
    }
#else
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

private:
#if FLAGTREE_DEBUGGER_HAS_MUSA_RUNTIME
  void releaseRetainedPrimaryContext() {
    if (retainedPrimaryDevice_ >= 0) {
      (void)muDevicePrimaryCtxRelease(
          static_cast<MUdevice>(retainedPrimaryDevice_));
    }
    retainedPrimaryDevice_ = -1;
    retainedPrimaryContext_ = nullptr;
  }

  [[noreturn]] static void throwMusaError(const char *call, MUresult error) {
    const char *name = nullptr;
    const char *message = nullptr;
    muGetErrorName(error, &name);
    muGetErrorString(error, &message);
    failRuntime(std::string(call) + " failed with " +
                (name ? name : "MUSA error") + ": " +
                (message ? message : "unknown error"));
  }

  static void checkMusa(MUresult error, const char *call) {
    if (error != MUSA_SUCCESS) {
      throwMusaError(call, error);
    }
  }

  int retainedPrimaryDevice_ = -1;
  MUcontext retainedPrimaryContext_ = nullptr;
#endif
};

class CoreXRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  // FlagPrism: NVIDIA's driver exposes the same ABI as CoreX, but the
  // supported CUDA driver rejects the synchronous cuMemsetD8 entry point
  // after a primary-context allocation.  Keep the shared loader while
  // allowing CUDA to request the async entry point for the default stream.
  explicit CoreXRuntimeBackendAdapter(bool preferAsyncMemset = false,
                                      bool cudaDriverOnly = false)
      : preferAsyncMemset_(preferAsyncMemset), cudaDriverOnly_(cudaDriverOnly) {
    load();
  }

  ~CoreXRuntimeBackendAdapter() override {
#if defined(__linux__)
    restorePreviousContext();
    if (library_) {
      dlclose(library_);
    }
#endif
  }

  TransferDriverKind driverKind() const override {
    return TransferDriverKind::COREX;
  }

  const char *name() const override { return "corex"; }

  bool isAvailable() const override { return loaded_; }

  void setDevice(uint32_t deviceId) override {
#if defined(__linux__)
    require(ctxGetCurrent_ != nullptr && ctxGetDevice_ != nullptr &&
                primaryCtxRetain_ != nullptr && primaryCtxRelease_ != nullptr &&
                ctxSetCurrent_ != nullptr,
            "cuCtxSetCurrent");

    void *currentContext = nullptr;
    int currentDevice = -1;
    if (ctxGetCurrent_(&currentContext) == 0 && currentContext != nullptr &&
        ctxGetDevice_(&currentDevice) == 0 &&
        currentDevice == static_cast<int>(deviceId)) {
      if (retainedPrimaryDevice_ >= 0 &&
          retainedPrimaryDevice_ != static_cast<int>(deviceId)) {
        releaseRetainedPrimaryContext();
      }
      return;
    }

    if (retainedPrimaryDevice_ == static_cast<int>(deviceId) &&
        retainedPrimaryContext_ != nullptr) {
      if (!previousContextCaptured_) {
        previousContext_ = currentContext;
        previousContextCaptured_ = true;
      }
      check(ctxSetCurrent_(retainedPrimaryContext_), "cuCtxSetCurrent");
      return;
    }

    // FlagPrism: the transfer engine temporarily selects the requested CUDA
    // primary context. Restore the caller's context when this engine is gone.
    if (!previousContextCaptured_) {
      previousContext_ = currentContext;
      previousContextCaptured_ = true;
    }
    void *primaryContext = nullptr;
    check(primaryCtxRetain_(&primaryContext, static_cast<int>(deviceId)),
          "cuDevicePrimaryCtxRetain");
    const Result setResult = ctxSetCurrent_(primaryContext);
    if (setResult != 0) {
      (void)primaryCtxRelease_(static_cast<int>(deviceId));
      failRuntime(std::string("cuCtxSetCurrent failed with ") +
                  (cudaDriverOnly_ ? "CUDA" : "CoreX") + " driver error=" +
                  std::to_string(setResult) + " (library=" + loadedFrom_ + ")");
    }

    releaseRetainedPrimaryContext();
    retainedPrimaryDevice_ = static_cast<int>(deviceId);
    retainedPrimaryContext_ = primaryContext;
#else
    (void)deviceId;
    throwUnavailableBackend(*this);
#endif
  }

  void *allocateDevice(size_t bytes) override {
#if defined(__linux__)
    require(allocateDevice_ != nullptr, "cuMemAlloc");
    uint64_t ptr = 0;
    check(allocateDevice_(&ptr, bytes), "cuMemAlloc");
    return reinterpret_cast<void *>(static_cast<uintptr_t>(ptr));
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeDevice(void *ptr) override {
#if defined(__linux__)
    if (!ptr) {
      return;
    }
    require(freeDevice_ != nullptr, "cuMemFree");
    check(freeDevice_(reinterpret_cast<uint64_t>(ptr)), "cuMemFree");
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void *allocateHost(size_t bytes) override {
#if defined(__linux__)
    require(allocateHost_ != nullptr, "cuMemHostAlloc");
    void *ptr = nullptr;
    check(allocateHost_(&ptr, bytes, 0), "cuMemHostAlloc");
    return ptr;
#else
    (void)bytes;
    throwUnavailableBackend(*this);
#endif
  }

  void freeHost(void *ptr) override {
#if defined(__linux__)
    if (!ptr) {
      return;
    }
    require(freeHost_ != nullptr, "cuMemFreeHost");
    check(freeHost_(ptr), "cuMemFreeHost");
#else
    (void)ptr;
    throwUnavailableBackend(*this);
#endif
  }

  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t streamHandle) override {
#if defined(__linux__)
    if (!ptr || bytes == 0) {
      return;
    }
    const uint64_t devicePtr = reinterpret_cast<uint64_t>(ptr);
    if (preferAsyncMemset_ && memsetAsync_) {
      check(memsetAsync_(devicePtr, static_cast<unsigned char>(value), bytes,
                         reinterpret_cast<void *>(streamHandle)),
            "cuMemsetD8Async");
      if (streamHandle == 0) {
        check(synchronize_(nullptr), "cuStreamSynchronize(default)");
      }
      return;
    }
    if (streamHandle != 0 && memsetAsync_) {
      check(memsetAsync_(devicePtr, static_cast<unsigned char>(value), bytes,
                         reinterpret_cast<void *>(streamHandle)),
            "cuMemsetD8Async");
      return;
    }
    if (memset_) {
      check(memset_(devicePtr, static_cast<unsigned char>(value), bytes),
            "cuMemsetD8");
      return;
    }
    require(memsetAsync_ != nullptr, "cuMemsetD8");
    check(memsetAsync_(devicePtr, static_cast<unsigned char>(value), bytes,
                       reinterpret_cast<void *>(streamHandle)),
          "cuMemsetD8Async");
    if (streamHandle == 0) {
      check(synchronize_(nullptr), "cuStreamSynchronize(default)");
    }
#else
    (void)ptr;
    (void)value;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyHostToDevice(void *deviceDst, const void *hostSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if defined(__linux__)
    if (!deviceDst || !hostSrc || bytes == 0) {
      return;
    }
    const uint64_t devicePtr = reinterpret_cast<uint64_t>(deviceDst);
    if (streamHandle != 0 && copyHostToDeviceAsync_) {
      check(copyHostToDeviceAsync_(devicePtr, hostSrc, bytes,
                                   reinterpret_cast<void *>(streamHandle)),
            "cuMemcpyHtoDAsync");
      return;
    }
    if (copyHostToDevice_) {
      check(copyHostToDevice_(devicePtr, hostSrc, bytes), "cuMemcpyHtoD");
    } else {
      require(copyHostToDeviceAsync_ != nullptr, "cuMemcpyHtoD");
      check(copyHostToDeviceAsync_(devicePtr, hostSrc, bytes, nullptr),
            "cuMemcpyHtoDAsync(default)");
      check(synchronize_(nullptr), "cuStreamSynchronize(default)");
    }
#else
    (void)deviceDst;
    (void)hostSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void copyDeviceToHost(void *hostDst, const void *deviceSrc, size_t bytes,
                        uint64_t streamHandle) override {
#if defined(__linux__)
    if (!hostDst || !deviceSrc || bytes == 0) {
      return;
    }
    const uint64_t devicePtr = reinterpret_cast<uint64_t>(deviceSrc);
    if (streamHandle != 0 && copyDeviceToHostAsync_) {
      check(copyDeviceToHostAsync_(hostDst, devicePtr, bytes,
                                   reinterpret_cast<void *>(streamHandle)),
            "cuMemcpyDtoHAsync");
      return;
    }
    if (copyDeviceToHost_) {
      check(copyDeviceToHost_(hostDst, devicePtr, bytes), "cuMemcpyDtoH");
    } else {
      require(copyDeviceToHostAsync_ != nullptr, "cuMemcpyDtoH");
      check(copyDeviceToHostAsync_(hostDst, devicePtr, bytes, nullptr),
            "cuMemcpyDtoHAsync(default)");
      check(synchronize_(nullptr), "cuStreamSynchronize(default)");
    }
#else
    (void)hostDst;
    (void)deviceSrc;
    (void)bytes;
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

  void synchronize(uint64_t streamHandle) override {
#if defined(__linux__)
    if (streamHandle == 0) {
      return;
    }
    require(synchronize_ != nullptr, "cuStreamSynchronize");
    check(synchronize_(reinterpret_cast<void *>(streamHandle)),
          "cuStreamSynchronize");
#else
    (void)streamHandle;
    throwUnavailableBackend(*this);
#endif
  }

private:
#if defined(__linux__)
  using Result = int;
  using Init = Result (*)(unsigned int);
  using PrimaryCtxRetain = Result (*)(void **, int);
  using PrimaryCtxRelease = Result (*)(int);
  using CtxSetCurrent = Result (*)(void *);
  using CtxGetCurrent = Result (*)(void **);
  using CtxGetDevice = Result (*)(int *);
  using MemAlloc = Result (*)(uint64_t *, size_t);
  using MemFree = Result (*)(uint64_t);
  using HostAlloc = Result (*)(void **, size_t, unsigned int);
  using HostFree = Result (*)(void *);
  using Memset = Result (*)(uint64_t, unsigned char, size_t);
  using MemsetAsync = Result (*)(uint64_t, unsigned char, size_t, void *);
  using CopyH2D = Result (*)(uint64_t, const void *, size_t);
  using CopyH2DAsync = Result (*)(uint64_t, const void *, size_t, void *);
  using CopyD2H = Result (*)(void *, uint64_t, size_t);
  using CopyD2HAsync = Result (*)(void *, uint64_t, size_t, void *);
  using Synchronize = Result (*)(void *);

  template <typename Function>
  Function loadSymbol(std::initializer_list<const char *> names) {
    if (!library_) {
      return nullptr;
    }
    for (const char *name : names) {
      if (void *symbol = dlsym(library_, name)) {
        return reinterpret_cast<Function>(symbol);
      }
    }
    return nullptr;
  }

  void load() {
    const char *env =
        std::getenv(cudaDriverOnly_ ? "FLAGTREE_DEBUGGER_CUDA_DRIVER_LIBRARY"
                                    : "FLAGTREE_DEBUGGER_COREX_DRIVER_LIBRARY");
    std::vector<std::string> candidates;
    if (env && *env) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libcuda.so.1");
    candidates.emplace_back("libcuda.so");
    if (!cudaDriverOnly_) {
      candidates.emplace_back("/usr/local/corex-4.4.0/lib64/libcuda.so.1");
      candidates.emplace_back("/usr/local/corex-4.4.0/lib64/libcuda.so");
      candidates.emplace_back("/usr/local/corex/lib/libcuda.so.1");
      candidates.emplace_back("/usr/local/corex/lib/libcuda.so");
    }

    for (const auto &candidate : candidates) {
      library_ = dlopen(candidate.c_str(), RTLD_LOCAL | RTLD_LAZY);
      if (library_) {
        loadedFrom_ = candidate;
        break;
      }
    }
    if (!library_) {
      return;
    }

    init_ = loadSymbol<Init>({"cuInit"});
    primaryCtxRetain_ =
        loadSymbol<PrimaryCtxRetain>({"cuDevicePrimaryCtxRetain"});
    primaryCtxRelease_ =
        loadSymbol<PrimaryCtxRelease>({"cuDevicePrimaryCtxRelease"});
    ctxSetCurrent_ = loadSymbol<CtxSetCurrent>({"cuCtxSetCurrent"});
    ctxGetCurrent_ = loadSymbol<CtxGetCurrent>({"cuCtxGetCurrent"});
    ctxGetDevice_ = loadSymbol<CtxGetDevice>({"cuCtxGetDevice"});
    allocateDevice_ = loadSymbol<MemAlloc>({"cuMemAlloc_v2", "cuMemAlloc"});
    freeDevice_ = loadSymbol<MemFree>({"cuMemFree_v2", "cuMemFree"});
    allocateHost_ = loadSymbol<HostAlloc>({"cuMemHostAlloc"});
    freeHost_ = loadSymbol<HostFree>({"cuMemFreeHost"});
    memset_ = loadSymbol<Memset>({"cuMemsetD8"});
    memsetAsync_ = loadSymbol<MemsetAsync>({"cuMemsetD8Async"});
    copyHostToDevice_ =
        loadSymbol<CopyH2D>({"cuMemcpyHtoD_v2", "cuMemcpyHtoD"});
    copyHostToDeviceAsync_ =
        loadSymbol<CopyH2DAsync>({"cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync"});
    copyDeviceToHost_ =
        loadSymbol<CopyD2H>({"cuMemcpyDtoH_v2", "cuMemcpyDtoH"});
    copyDeviceToHostAsync_ =
        loadSymbol<CopyD2HAsync>({"cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync"});
    synchronize_ = loadSymbol<Synchronize>({"cuStreamSynchronize"});

    loaded_ = init_ && primaryCtxRetain_ && primaryCtxRelease_ &&
              ctxSetCurrent_ && ctxGetCurrent_ && ctxGetDevice_ &&
              allocateDevice_ && freeDevice_ && allocateHost_ && freeHost_ &&
              (memset_ || memsetAsync_) &&
              (copyHostToDevice_ || copyHostToDeviceAsync_) &&
              (copyDeviceToHost_ || copyDeviceToHostAsync_) && synchronize_;
    if (loaded_) {
      check(init_(0), "cuInit");
    }
  }

  [[noreturn]] void unavailable(const char *call) const {
    failRuntime(std::string(cudaDriverOnly_ ? "CUDA" : "CoreX") +
                " driver symbol unavailable: " + call);
  }

  void require(bool present, const char *call) const {
    if (!present) {
      unavailable(call);
    }
  }

  void check(Result result, const char *call) const {
    if (result != 0) {
      failRuntime(std::string(call) + " failed with " +
                  (cudaDriverOnly_ ? "CUDA" : "CoreX") + " driver error=" +
                  std::to_string(result) + " (library=" + loadedFrom_ + ")");
    }
  }

  void restorePreviousContext() {
    if (previousContextCaptured_ && ctxSetCurrent_) {
      // FlagPrism: do not leak the adapter's temporary primary context into
      // the caller's CUDA context stack.
      (void)ctxSetCurrent_(previousContext_);
    }
    releaseRetainedPrimaryContext();
    previousContextCaptured_ = false;
    previousContext_ = nullptr;
  }

  void releaseRetainedPrimaryContext() {
    if (retainedPrimaryDevice_ >= 0 && primaryCtxRelease_) {
      (void)primaryCtxRelease_(retainedPrimaryDevice_);
    }
    retainedPrimaryDevice_ = -1;
    retainedPrimaryContext_ = nullptr;
  }

  void *library_ = nullptr;
  std::string loadedFrom_;
  Init init_ = nullptr;
  PrimaryCtxRetain primaryCtxRetain_ = nullptr;
  PrimaryCtxRelease primaryCtxRelease_ = nullptr;
  CtxSetCurrent ctxSetCurrent_ = nullptr;
  CtxGetCurrent ctxGetCurrent_ = nullptr;
  CtxGetDevice ctxGetDevice_ = nullptr;
  int retainedPrimaryDevice_ = -1;
  void *retainedPrimaryContext_ = nullptr;
  void *previousContext_ = nullptr;
  bool previousContextCaptured_ = false;
  MemAlloc allocateDevice_ = nullptr;
  MemFree freeDevice_ = nullptr;
  HostAlloc allocateHost_ = nullptr;
  HostFree freeHost_ = nullptr;
  Memset memset_ = nullptr;
  MemsetAsync memsetAsync_ = nullptr;
  CopyH2D copyHostToDevice_ = nullptr;
  CopyH2DAsync copyHostToDeviceAsync_ = nullptr;
  CopyD2H copyDeviceToHost_ = nullptr;
  CopyD2HAsync copyDeviceToHostAsync_ = nullptr;
  Synchronize synchronize_ = nullptr;
#endif
#if !defined(__linux__)
  void load() {}
#endif
  bool preferAsyncMemset_ = false;
  bool cudaDriverOnly_ = false;
  bool loaded_ = false;
};

// FlagPrism: NVIDIA and Tianshu expose the same CUDA driver ABI. Reuse the
// already validated CoreX-compatible loader for NVIDIA instead of introducing
// a second allocator/copy implementation.
class CudaRuntimeBackendAdapter final : public RuntimeBackendAdapter {
public:
  TransferDriverKind driverKind() const override {
    return TransferDriverKind::CUDA;
  }

  const char *name() const override { return "cuda"; }

  bool isAvailable() const override { return delegate_.isAvailable(); }

  void setDevice(uint32_t deviceId) override { delegate_.setDevice(deviceId); }

  void *allocateDevice(size_t bytes) override {
    return delegate_.allocateDevice(bytes);
  }

  void freeDevice(void *ptr) override { delegate_.freeDevice(ptr); }

  void *allocateHost(size_t bytes) override {
    return delegate_.allocateHost(bytes);
  }

  void freeHost(void *ptr) override { delegate_.freeHost(ptr); }

  void memsetDevice(void *ptr, int value, size_t bytes,
                    uint64_t streamHandle) override {
    delegate_.memsetDevice(ptr, value, bytes, streamHandle);
  }

  void copyHostToDevice(void *deviceDst, const void *hostSrc, size_t bytes,
                        uint64_t streamHandle) override {
    delegate_.copyHostToDevice(deviceDst, hostSrc, bytes, streamHandle);
  }

  void copyDeviceToHost(void *hostDst, const void *deviceSrc, size_t bytes,
                        uint64_t streamHandle) override {
    delegate_.copyDeviceToHost(hostDst, deviceSrc, bytes, streamHandle);
  }

  void synchronize(uint64_t streamHandle) override {
    delegate_.synchronize(streamHandle);
  }

private:
  // FlagPrism: select CUDA's async memset behavior without duplicating the
  // CoreX/CUDA driver symbol loader and allocation/copy implementation.
  CoreXRuntimeBackendAdapter delegate_{true, true};
};

struct BackendTransferAllocation {
  void *deviceAllocation = nullptr;
  void *hostAllocation = nullptr;
  void *deviceBuffer = nullptr;
  void *hostBuffer = nullptr;
  size_t bytes = 0;
  size_t physicalBytes = 0;
  size_t guardBytesPerSide = 0;
  std::exception_ptr releaseFailure;
  bool asyncExportPending = false;
  bool asyncCopySubmitted = false;
};

void synthesizeExportHeader(const DebugLaunchContext &ctx,
                            BackendTransferAllocation &allocation) {
  if ((ctx.runtimeMetadata.recordLayout == "gcu_execution_timeline_v3" ||
       (ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v4" ||
        ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v5")) ||
      ctx.runtimeMetadata.recordLayout == "gcu_first_last_timeline_v2" ||
      ctx.runtimeMetadata.recordLayout == "selected_dynamic_timeline_v1" ||
      ctx.runtimeMetadata.recordLayout == "gcu_site_census_v1" ||
      ctx.runtimeMetadata.recordLayout == "ascend_actor_dynamic_v1" ||
      ctx.runtimeMetadata.recordLayout == "ascend_source_census_v1" ||
      (ctx.runtimeMetadata.recordLayout == "ascend_source_census_v2" ||
       ctx.runtimeMetadata.recordLayout == "ascend_source_census_v3"))
    return; // The actual writer publishes its own counts, including overflow.
  if (!ctx.runtimeMetadata.hasLaunchGrid ||
      ctx.runtimeMetadata.recordsPerInstance == 0 || !allocation.hostBuffer ||
      allocation.bytes < sizeof(RingBufferHeader)) {
    return;
  }

  auto *header = reinterpret_cast<RingBufferHeader *>(allocation.hostBuffer);
  uint64_t totalSlots =
      saturatingMul(ctx.runtimeMetadata.gridX, ctx.runtimeMetadata.gridY);
  totalSlots = saturatingMul(totalSlots, ctx.runtimeMetadata.gridZ);
  totalSlots =
      saturatingMul(totalSlots, ctx.runtimeMetadata.recordsPerInstance);
  const uint64_t capacity = header->capacity;
  const uint64_t overflow = totalSlots > capacity ? totalSlots - capacity : 0;

  header->writeIdx = saturatingU32(totalSlots);
  header->overflowCount = saturatingU32(overflow);
  if (overflow != 0)
    header->flags |= RB_FLAG_OVERFLOW;
  else
    header->flags &= ~static_cast<uint32_t>(RB_FLAG_OVERFLOW);
}

class RealTransferEngine final : public TransferEngine {
public:
  explicit RealTransferEngine(const TransferEngineOptions &options)
      : options_(options), adapter_(createRuntimeBackendAdapter(options)) {}

  DebugLaunchContext
  prepare(const BufferMeta &meta, const DebugBufferPlan &plan,
          const DebugRuntimeMetadata &runtimeMetadata) override {
    // Reject incompatible driver/metadata combinations before probing an SDK
    // or allocating any storage. This is a caller error, not an abort
    // condition.
    if ((options_.driverKind == TransferDriverKind::CANN &&
         meta.backendKind != BackendKind::CANN) ||
        (options_.driverKind == TransferDriverKind::TOPS &&
         meta.backendKind != BackendKind::ENFLAME) ||
        (options_.driverKind == TransferDriverKind::COREX &&
         meta.backendKind != BackendKind::TIANSHU) ||
        (options_.driverKind == TransferDriverKind::MUSA &&
         meta.backendKind != BackendKind::MUSA))
      throw std::invalid_argument(
          "Transfer driver and BufferMeta.backendKind mismatch");
    const bool firstLast =
        runtimeMetadata.recordLayout == "gcu_first_last_timeline_v2" ||
        (runtimeMetadata.recordLayout == "gcu_execution_timeline_v3" ||
         (runtimeMetadata.recordLayout == "gcu_execution_phase_v4" ||
          runtimeMetadata.recordLayout == "gcu_execution_phase_v5"));
    uint64_t programCount = 0;
    if (firstLast) {
      programCount = saturatingMul(
          saturatingMul(runtimeMetadata.gridX, runtimeMetadata.gridY),
          runtimeMetadata.gridZ);
      if (meta.backendKind != BackendKind::ENFLAME ||
          !runtimeMetadata.hasLaunchGrid || !programCount ||
          programCount > std::numeric_limits<int32_t>::max() ||
          !plan.recordCapacity || plan.recordCapacity > 16384 ||
          plan.recordSize !=
              ((runtimeMetadata.recordLayout == "gcu_execution_timeline_v3" ||
                (runtimeMetadata.recordLayout == "gcu_execution_phase_v4" ||
                 runtimeMetadata.recordLayout == "gcu_execution_phase_v5"))
                   ? ((runtimeMetadata.recordLayout ==
                           "gcu_execution_phase_v4" ||
                       runtimeMetadata.recordLayout == "gcu_execution_phase_v5")
                          ? 48
                          : 128)
                   : 64) ||
          plan.payloadBytes)
        throw std::invalid_argument(
            "Invalid GCU first/last storage geometry or ABI");
    }
    // Enflame full-payload lowering elides per-record bounds masks. Enforce
    // its precondition here too, so native callers share the Python guard.
    if (meta.backendKind == BackendKind::ENFLAME && plan.payloadBytes) {
      if (runtimeMetadata.recordLayout == "selected_dynamic_timeline_v1" ||
          !runtimeMetadata.hasLaunchGrid || !runtimeMetadata.recordsPerInstance)
        throw std::invalid_argument(
            "Enflame full dump requires launch grid and record count");
      uint64_t slots =
          saturatingMul(runtimeMetadata.gridX, runtimeMetadata.gridY);
      slots = saturatingMul(slots, runtimeMetadata.gridZ);
      slots = saturatingMul(slots, runtimeMetadata.recordsPerInstance);
      if (slots > plan.recordCapacity)
        throw std::invalid_argument(
            "Enflame full dump record capacity is insufficient");
      const uint64_t limit = std::numeric_limits<uint32_t>::max();
      const uint64_t recordBytes =
          saturatingMul(plan.recordCapacity, plan.recordSize);
      if (recordBytes > limit - sizeof(RingBufferHeader) ||
          plan.payloadBytes > limit - sizeof(RingBufferHeader) - recordBytes)
        throw std::invalid_argument(
            "Enflame full dump buffer must fit 32-bit payload offsets");
    }
    if ((options_.driverKind == TransferDriverKind::CANN ||
         options_.driverKind == TransferDriverKind::TOPS) &&
        (!adapter_ || !adapter_->isAvailable()))
      throw std::runtime_error(std::string("FlagPrism ") +
                               (options_.driverKind == TransferDriverKind::CANN
                                    ? "CANN"
                                    : "Enflame") +
                               " debugger runtime is unavailable in this build "
                               "or has no usable device; "
                               "install a runtime built with the corresponding "
                               "SDK before preparing a launch");
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (options_.driverKind == TransferDriverKind::CANN)
      requireCannEager(options_.streamHandle);
#endif
#if FLAGTREE_DEBUGGER_HAS_ENFLAME_RUNTIME
    if (options_.driverKind == TransferDriverKind::TOPS)
      adapter_->requireEager(options_.streamHandle);
#endif
    ensureAdapterReady(meta);

    DebugLaunchContext ctx;
    ctx.meta = meta;
    ctx.bufferPlan = plan;
    ctx.runtimeMetadata = runtimeMetadata;
    ctx.recordCapacity = plan.recordCapacity;
    ctx.streamHandle = options_.streamHandle;
    ctx.layout = computeBufferLayout(plan.recordCapacity, plan.recordSize,
                                     plan.payloadBytes);
    if (runtimeMetadata.recordLayout == "gcu_execution_phase_v5") {
      ctx.layout.headerBytes += 32;
      ctx.layout.payloadOffset += 32;
      ctx.layout.totalBytes += 32;
    }
    if (firstLast)
      ctx.layout.totalBytes *= programCount > 1 ? 2 : 1;
    ctx.bufferSize = ctx.layout.totalBytes;

    auto allocation = std::make_unique<BackendTransferAllocation>();
    allocation->bytes = ctx.bufferSize;
    allocation->guardBytesPerSide = firstLast ? 64 : 0;
    const size_t guards = 2 * allocation->guardBytesPerSide;
    if (ctx.bufferSize > std::numeric_limits<size_t>::max() - guards)
      throw std::runtime_error("guarded runtime allocation size overflow");
    allocation->physicalBytes = ctx.bufferSize + guards;
    allocation->deviceAllocation =
        adapter_->allocateDevice(allocation->physicalBytes);
    if (!allocation->deviceAllocation) {
      if (options_.driverKind == TransferDriverKind::CANN ||
          options_.driverKind == TransferDriverKind::TOPS)
        throw std::runtime_error("failed to allocate runtime device buffer");
      failRuntime("failed to allocate runtime device buffer");
    }
    allocation->deviceBuffer =
        static_cast<uint8_t *>(allocation->deviceAllocation) +
        allocation->guardBytesPerSide;

    try {
      if (runtimeMetadata.recordLayout == "ascend_source_census_v3" &&
          reinterpret_cast<uintptr_t>(allocation->deviceBuffer) % 64)
        throw std::runtime_error(
            "Ascend census v3 requires 64-byte aligned device storage");
      allocation->hostAllocation =
          adapter_->allocateHost(allocation->physicalBytes);
      if (!allocation->hostAllocation) {
        if (options_.driverKind == TransferDriverKind::CANN ||
            options_.driverKind == TransferDriverKind::TOPS)
          throw std::runtime_error("failed to allocate runtime host buffer");
        failRuntime("failed to allocate runtime host buffer");
      }
      allocation->hostBuffer =
          static_cast<uint8_t *>(allocation->hostAllocation) +
          allocation->guardBytesPerSide;
    } catch (...) {
      // Preserve the allocation error even if rollback itself also fails.
      try {
        adapter_->freeDevice(allocation->deviceAllocation);
      } catch (const std::exception &error) {
        std::fprintf(stderr, "FlagPrism debugger allocation rollback: %s\n",
                     error.what());
      }
      throw;
    }

    std::memset(allocation->hostAllocation, 165, allocation->physicalBytes);
    std::memset(allocation->hostBuffer, 0, ctx.bufferSize);
    ctx.deviceCtrlPtr = allocation->deviceBuffer;
    ctx.hostBufferPtr = allocation->hostBuffer;

    std::lock_guard<std::mutex> lock(mutex_);
    if (allocations_.find(ctx.deviceCtrlPtr) != allocations_.end()) {
      // An SDK may reuse an address whose previous free returned an error.
      // Never let a stale quarantined context address a different allocation.
      for (bool host : {true, false}) {
        try {
          if (host)
            adapter_->freeHost(allocation->hostAllocation);
          else
            adapter_->freeDevice(allocation->deviceAllocation);
        } catch (const std::exception &error) {
          std::fprintf(stderr, "FlagPrism allocation collision cleanup: %s\n",
                       error.what());
        }
      }
      throw std::runtime_error("SDK allocation reused a retained runtime "
                               "identity; context remains quarantined");
    }
    allocations_[ctx.deviceCtrlPtr] = std::move(allocation);
    return ctx;
  }

  uint64_t hiddenArg(const DebugLaunchContext &ctx) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!findAllocationLocked(ctx))
      throw std::runtime_error("Runtime allocation is no longer active");
    return reinterpret_cast<uint64_t>(ctx.deviceCtrlPtr);
  }

  void initHeader(const DebugLaunchContext &ctx) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *allocation = findAllocationLocked(ctx);
    if (!allocation) {
      return;
    }

    std::memset(allocation->hostBuffer, 0, allocation->bytes);
    // Initialize timeline storage on the launch stream so setup is ordered
    // before its writer without depending on default-stream synchronization.
    // Legacy layouts retain their synchronous initialization behavior.
    const uint64_t initializationStream =
        ((ctx.runtimeMetadata.recordLayout == "gcu_execution_timeline_v3" ||
          (ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v4" ||
           ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v5")) ||
         ctx.runtimeMetadata.recordLayout == "gcu_first_last_timeline_v2" ||
         ctx.runtimeMetadata.recordLayout == "gcu_site_census_v1" ||
         ctx.runtimeMetadata.recordLayout == "ascend_source_census_v1" ||
         (ctx.runtimeMetadata.recordLayout == "ascend_source_census_v2" ||
          ctx.runtimeMetadata.recordLayout == "ascend_source_census_v3"))
            ? ctx.streamHandle
            : 0;
    if (allocation->guardBytesPerSide)
      adapter_->memsetDevice(allocation->deviceAllocation, 165,
                             allocation->physicalBytes, initializationStream);
    adapter_->memsetDevice(allocation->deviceBuffer, 0, allocation->bytes,
                           initializationStream);

    if (ctx.runtimeMetadata.recordLayout == "ascend_actor_dynamic_v1" ||
        ctx.runtimeMetadata.recordLayout == "ascend_source_census_v1" ||
        (ctx.runtimeMetadata.recordLayout == "ascend_source_census_v2" ||
         ctx.runtimeMetadata.recordLayout == "ascend_source_census_v3")) {
      allocation->asyncExportPending = false;
      allocation->asyncCopySubmitted = false;
      return; // Actor-local headers are initialized by the actual selected
              // writers.
    }

    RingBufferHeader header{};
    header.writeIdx = 0;
    header.capacity = ctx.recordCapacity;
    header.overflowCount = 0;
    header.flags = RB_FLAG_NONE;
    header.recordSize = ctx.bufferPlan.recordSize;
    header.payloadOffset = static_cast<uint32_t>(ctx.layout.payloadOffset);
    header.reserved0 = 0;
    header.reserved1 = 0;

    const bool firstLast =
        ctx.runtimeMetadata.recordLayout == "gcu_first_last_timeline_v2" ||
        (ctx.runtimeMetadata.recordLayout == "gcu_execution_timeline_v3" ||
         (ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v4" ||
          ctx.runtimeMetadata.recordLayout == "gcu_execution_phase_v5"));
    uint64_t programs = saturatingMul(
        saturatingMul(ctx.runtimeMetadata.gridX, ctx.runtimeMetadata.gridY),
        ctx.runtimeMetadata.gridZ);
    const unsigned slots = firstLast && programs > 1 ? 2 : 1;
    for (unsigned slot = 0; slot < slots; ++slot) {
      // reserved1 names the actual logical program in this versioned layout.
      header.reserved1 =
          firstLast && slot ? static_cast<uint32_t>(programs - 1) : 0;
      size_t offset = slot * ctx.layout.payloadOffset;
      auto *host = static_cast<uint8_t *>(allocation->hostBuffer) + offset;
      auto *device = static_cast<uint8_t *>(allocation->deviceBuffer) + offset;
      std::memcpy(host, &header, sizeof(header));
      adapter_->copyHostToDevice(device, host, sizeof(header),
                                 initializationStream);
    }
    allocation->asyncExportPending = false;
    allocation->asyncCopySubmitted = false;
  }

  DebugExportedRun syncExport(const DebugLaunchContext &ctx) override {
    DebugExportedRun run;
    run.meta = ctx.meta;
    run.runtimeMetadata = ctx.runtimeMetadata;

    std::lock_guard<std::mutex> lock(mutex_);
    auto *allocation = findAllocationLocked(ctx);
    if (!allocation) {
      return run;
    }

    copyDeviceToHostLocked(ctx, *allocation);
    auto *begin = reinterpret_cast<const uint8_t *>(allocation->hostBuffer);
    run.rawBuffer.assign(begin, begin + allocation->bytes);
    return run;
  }

  void asyncExport(const DebugLaunchContext &ctx) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *allocation = findAllocationLocked(ctx);
    if (!allocation) {
      return;
    }
    const uint64_t streamHandle = resolveStreamHandle(ctx, options_);
    allocation->asyncCopySubmitted = false;
    if (options_.driverKind != TransferDriverKind::HOST && streamHandle != 0) {
      adapter_->copyDeviceToHost(allocation->hostAllocation,
                                 allocation->deviceAllocation,
                                 allocation->physicalBytes, streamHandle);
      allocation->asyncCopySubmitted = true;
    }
    allocation->asyncExportPending = true;
  }

  void waitAsyncExport(const DebugLaunchContext &ctx) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *allocation = findAllocationLocked(ctx);
    if (!allocation || !allocation->asyncExportPending) {
      return;
    }
    if (!allocation->asyncCopySubmitted) {
      copyDeviceToHostLocked(ctx, *allocation);
      return;
    }
    finalizeAsyncCopyLocked(ctx, *allocation);
  }

  void release(DebugLaunchContext &ctx) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocations_.find(ctx.deviceCtrlPtr);
    std::exception_ptr releaseError;
    if (it != allocations_.end()) {
      auto &allocation = *it->second;
      if (allocation.releaseFailure)
        throw std::runtime_error("Native release outcome is unknown; "
                                 "allocation remains quarantined");
      // An SDK error does not prove that free had no side effects. Attempt each
      // resource once, retain an unknown outcome, and never retry that pointer.
      try {
        adapter_->freeHost(allocation.hostAllocation);
        allocation.hostAllocation = nullptr;
      } catch (...) {
        releaseError = std::current_exception();
      }
      try {
        adapter_->freeDevice(allocation.deviceAllocation);
        allocation.deviceAllocation = nullptr;
      } catch (...) {
        if (!releaseError)
          releaseError = std::current_exception();
      }
      if (releaseError) {
        allocation.releaseFailure = releaseError;
        try {
          std::rethrow_exception(releaseError);
        } catch (const std::exception &error) {
          throw std::runtime_error(
              std::string(
                  "Native release outcome unknown; allocation quarantined: ") +
              error.what());
        } catch (...) {
          throw std::runtime_error(
              "Native release outcome unknown; allocation quarantined");
        }
      }
      allocations_.erase(it);
    }

    ctx.deviceCtrlPtr = nullptr;
    ctx.hostBufferPtr = nullptr;
    ctx.bufferSize = 0;
    ctx.recordCapacity = 0;
    ctx.streamHandle = 0;
    ctx.layout = {};
  }

private:
  void ensureAdapterReady(const BufferMeta &meta) const {
    if (!adapter_ || !adapter_->isAvailable()) {
      failRuntime(std::string("transfer engine driver '") +
                  getDriverKindName(options_.driverKind) +
                  "' is not available");
    }
    if (options_.driverKind == TransferDriverKind::CANN &&
        meta.backendKind != BackendKind::CANN) {
      failRuntime("cann transfer driver requires BufferMeta.backendKind == "
                  "CANN");
    }
    if (options_.driverKind == TransferDriverKind::COREX &&
        meta.backendKind != BackendKind::TIANSHU) {
      failRuntime("corex transfer driver requires BufferMeta.backendKind == "
                  "TIANSHU");
    }
    if (options_.driverKind == TransferDriverKind::MUSA &&
        meta.backendKind != BackendKind::MUSA) {
      failRuntime("musa transfer driver requires BufferMeta.backendKind == "
                  "MUSA");
    }
    if (options_.driverKind == TransferDriverKind::CUDA &&
        meta.backendKind != BackendKind::CUDA) {
      failRuntime("cuda transfer driver requires BufferMeta.backendKind == "
                  "CUDA");
    }
    if (options_.driverKind == TransferDriverKind::TOPS &&
        meta.backendKind != BackendKind::ENFLAME) {
      failRuntime(
          "tops transfer driver requires BufferMeta.backendKind == ENFLAME");
    }
    // FlagPrism：reject backend mismatches before touching device pointers.
    if (options_.driverKind == TransferDriverKind::HIP) {
      if (meta.backendKind != BackendKind::HIP)
        failRuntime("HIP transfer requires HIP backend metadata");
      adapter_->setDevice(meta.deviceId);
    }
    if (options_.driverKind == TransferDriverKind::MACA) {
      if (meta.backendKind != BackendKind::METAX)
        failRuntime("maca transfer driver requires METAX metadata");
      adapter_->setDevice(meta.deviceId);
    }
    // FlagPrism end
    if (options_.driverKind == TransferDriverKind::COREX ||
        options_.driverKind == TransferDriverKind::TOPS ||
        options_.driverKind == TransferDriverKind::CUDA ||
        options_.driverKind == TransferDriverKind::MUSA) {
      adapter_->setDevice(meta.deviceId);
    }
#if FLAGTREE_DEBUGGER_HAS_CANN_RUNTIME
    if (options_.driverKind == TransferDriverKind::CANN) {
      aclrtContext context = nullptr;
      checkAcl(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
      if (context == nullptr) {
        failRuntime("cann transfer driver requires a current ACL context; "
                    "caller must set device/context before prepare()");
      }
    }
#endif
  }

  BackendTransferAllocation *
  findAllocationLocked(const DebugLaunchContext &ctx) {
    auto it = allocations_.find(ctx.deviceCtrlPtr);
    if (it == allocations_.end()) {
      return nullptr;
    }
    if (it->second->releaseFailure)
      throw std::runtime_error(
          "Native allocation is quarantined after an unknown release outcome");
    return it->second.get();
  }

  void copyDeviceToHostLocked(const DebugLaunchContext &ctx,
                              BackendTransferAllocation &allocation) {
    const uint64_t streamHandle = resolveStreamHandle(ctx, options_);
    adapter_->copyDeviceToHost(allocation.hostAllocation,
                               allocation.deviceAllocation,
                               allocation.physicalBytes, streamHandle);
    allocation.asyncCopySubmitted = streamHandle != 0;
    finalizeAsyncCopyLocked(ctx, allocation);
  }

  void finalizeAsyncCopyLocked(const DebugLaunchContext &ctx,
                               BackendTransferAllocation &allocation) {
    const uint64_t streamHandle = resolveStreamHandle(ctx, options_);
    adapter_->synchronize(streamHandle);
    synthesizeExportHeader(ctx, allocation);
    allocation.asyncCopySubmitted = false;
    allocation.asyncExportPending = false;
  }

  TransferEngineOptions options_;
  std::unique_ptr<RuntimeBackendAdapter> adapter_;
  std::mutex mutex_;
  std::unordered_map<void *, std::unique_ptr<BackendTransferAllocation>>
      allocations_;
};

} // namespace

TransferDriverKind resolveTransferDriverKind(BackendKind backendKind) {
  switch (backendKind) {
  // FlagPrism：dispatch metax metadata to native MACA transfers.
  case BackendKind::METAX:
    return TransferDriverKind::MACA;
  // FlagPrism end
  case BackendKind::ENFLAME:
    return TransferDriverKind::TOPS;
  case BackendKind::CANN:
    return TransferDriverKind::CANN;
  case BackendKind::TIANSHU:
    return TransferDriverKind::COREX;
  case BackendKind::UNKNOWN:
    return TransferDriverKind::HOST;
  case BackendKind::HIP:
    return TransferDriverKind::HIP;
  case BackendKind::CUDA:
    return TransferDriverKind::CUDA;
  case BackendKind::MUSA:
    return TransferDriverKind::MUSA;
  }
  return TransferDriverKind::HOST;
}

TransferEngineOptions makeTransferEngineOptions(BackendKind backendKind,
                                                uint64_t streamHandle) {
  TransferEngineOptions options;
  options.driverKind = resolveTransferDriverKind(backendKind);
  options.streamHandle = streamHandle;
  return options;
}

std::unique_ptr<RuntimeBackendAdapter>
createRuntimeBackendAdapter(const TransferEngineOptions &options) {
  switch (options.driverKind) {
  case TransferDriverKind::HIP:
#if FLAGTREE_DEBUGGER_HAS_HIP_RUNTIME
    return std::make_unique<HipRuntimeBackendAdapter>();
#else
    failRuntime("HIP runtime support is not compiled in");
#endif
  // FlagPrism：fail explicitly when MACA was not compiled.
  case TransferDriverKind::MACA:
#if FLAGTREE_DEBUGGER_HAS_MACA_RUNTIME
    return std::make_unique<MacaRuntimeBackendAdapter>();
#else
    failRuntime("MACA runtime support is not compiled in");
#endif
  // FlagPrism end
  case TransferDriverKind::TOPS:
#if FLAGTREE_DEBUGGER_HAS_ENFLAME_RUNTIME
    return std::make_unique<EnflameRuntimeBackendAdapter>();
#else
    throw std::runtime_error(
        "FlagPrism Enflame debugger runtime is unavailable in this build; "
        "install a runtime built with the TOPS SDK");
#endif
  case TransferDriverKind::HOST:
    return std::make_unique<HostRuntimeBackendAdapter>();
  case TransferDriverKind::CANN:
    return std::make_unique<CannRuntimeBackendAdapter>();
  case TransferDriverKind::COREX:
    return std::make_unique<CoreXRuntimeBackendAdapter>();
  case TransferDriverKind::MUSA:
    return std::make_unique<MusaRuntimeBackendAdapter>();
  case TransferDriverKind::CUDA:
    return std::make_unique<CudaRuntimeBackendAdapter>();
  }
  failRuntime(std::string("unsupported transfer driver '") +
              getDriverKindName(options.driverKind) + "'");
}

std::unique_ptr<TransferEngine>
createTransferEngine(const TransferEngineOptions &options) {
  return std::make_unique<RealTransferEngine>(options);
}

std::unique_ptr<TransferEngine> createTransferEngine(BackendKind backendKind,
                                                     uint64_t streamHandle) {
  return createTransferEngine(
      makeTransferEngineOptions(backendKind, streamHandle));
}

} // namespace debugger
} // namespace flagtree
} // namespace mlir
