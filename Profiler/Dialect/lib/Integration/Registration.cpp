#include "Integration/Registration.h"

#include "Conversion/ProtonGPUToLLVM/Passes.h"
#ifdef FLAGPRISM_PROTON_AMD
#include "Conversion/ProtonGPUToLLVM/ProtonAMDGPUToLLVM/Passes.h"
#endif
#ifdef FLAGPRISM_PROTON_NVIDIA
#include "Conversion/ProtonGPUToLLVM/ProtonNvidiaGPUToLLVM/Passes.h"
#endif
#include "Conversion/ProtonToProtonGPU/Passes.h"
#include "Dialect/Proton/IR/Dialect.h"
#include "Dialect/ProtonGPU/IR/Dialect.h"
#include "Dialect/ProtonGPU/Transforms/Passes.h"

#include "mlir/IR/DialectRegistry.h"

namespace mlir::triton::proton {

void registerFlagTreeProtonPassesAndDialects(mlir::DialectRegistry &registry) {
  registerConvertProtonToProtonGPU();
#ifdef FLAGPRISM_PROTON_NVIDIA
  gpu::registerConvertProtonNvidiaGPUToLLVM();
#endif
#ifdef FLAGPRISM_PROTON_AMD
  gpu::registerConvertProtonAMDGPUToLLVM();
#endif
  gpu::registerAllocateProtonSharedMemoryPass();
  gpu::registerAllocateProtonGlobalScratchBufferPass();
  gpu::registerScheduleBufferStorePass();
#ifdef FLAGPRISM_PROTON_AMD
  gpu::registerAddSchedBarriersPass();
#endif
  registry.insert<ProtonDialect, gpu::ProtonGPUDialect>();
}

} // namespace mlir::triton::proton
