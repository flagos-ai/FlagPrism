#pragma once

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Module.h"

namespace {
using namespace llvm;

#if defined(FLAGPRISM_MTHREADS_RECORDER)
constexpr const char *RecorderBackend = "mthreads";
constexpr const char *NativePayloadBinding = "existing_mthreads_payload_v1";
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
constexpr const char *RecorderBackend = "tianshu";
constexpr const char *NativePayloadBinding = "existing_tianshu_payload_v1";
#elif defined(FLAGPRISM_AMD_RECORDER)
constexpr const char *RecorderBackend = "amd";
constexpr const char *NativePayloadBinding = "existing_amd_payload_v1";
#elif defined(FLAGPRISM_HCU_RECORDER)
constexpr const char *RecorderBackend = "hcu";
constexpr const char *NativePayloadBinding = "existing_hcu_payload_v1";
#else
constexpr const char *RecorderBackend = "metax";
constexpr const char *NativePayloadBinding = "existing_metax_payload_v1";
#endif

#if defined(FLAGPRISM_AMD_RECORDER) || defined(FLAGPRISM_HCU_RECORDER)
constexpr StringLiteral DispatchIntrinsic = "llvm.amdgcn.dispatch.ptr";
#elif !defined(FLAGPRISM_MTHREADS_RECORDER) && !defined(FLAGPRISM_TIANSHU_RECORDER)
constexpr StringLiteral DispatchIntrinsic = "llvm.mxc.dispatch.ptr";
#endif

inline Value *reg(IRBuilder<> &b, Module &m, StringRef name) {
  StringRef suffix =
      name.consume_front("llvm.nvvm.read.ptx.sreg.") ? name : StringRef();
#if defined(FLAGPRISM_MTHREADS_RECORDER)
  if (suffix.empty())
    llvm_unreachable("Expected MUSA coordinate register");
  return b.CreateCall(
      m.getOrInsertFunction("llvm.musa.read.ptx.sreg." + suffix.str(),
                            FunctionType::get(b.getInt32Ty(), false)));
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
  if (suffix.empty())
    llvm_unreachable("Expected CoreX coordinate register");
  return b.CreateCall(
      m.getOrInsertFunction("llvm.nvvm.read.ptx.sreg." + suffix.str(),
                            FunctionType::get(b.getInt32Ty(), false)));
#else
  if (suffix == "tid.y" || suffix == "tid.z")
    return b.getInt32(0);
  if (suffix == "ntid.y" || suffix == "ntid.z")
    return b.getInt32(1);
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
  if (suffix == "tid.x")
    return b.CreateCall(m.getOrInsertFunction(
        "llvm.amdgcn.workitem.id.x", FunctionType::get(b.getInt32Ty(), false)));
  if (suffix.starts_with("ctaid."))
    return b.CreateCall(m.getOrInsertFunction(
        "llvm.amdgcn.workgroup.id." + suffix.drop_front(6).str(),
        FunctionType::get(b.getInt32Ty(), false)));
#else
  if (suffix == "tid.x")
    return b.CreateCall(m.getOrInsertFunction(
        "llvm.mxc.thread.id.x", FunctionType::get(b.getInt32Ty(), false)));
  if (suffix.starts_with("ctaid."))
    return b.CreateCall(
        m.getOrInsertFunction("llvm.mxc.block.id." + suffix.drop_front(6).str(),
                              FunctionType::get(b.getInt32Ty(), false)));
#endif
  unsigned dim = suffix.ends_with("x") ? 0 : suffix.ends_with("y") ? 1 : 2;
  Value *packet = b.CreateCall(m.getOrInsertFunction(
      DispatchIntrinsic,
      FunctionType::get(PointerType::get(b.getContext(), 4), false)));
  Value *blockAt = b.CreateGEP(b.getInt8Ty(), packet, b.getInt64(4 + dim * 2));
  Value *block =
      b.CreateZExt(b.CreateLoad(b.getInt16Ty(), blockAt), b.getInt32Ty());
  if (suffix.starts_with("ntid."))
    return block;
  if (!suffix.starts_with("nctaid."))
    llvm_unreachable("Unsupported register");
  Value *extentAt =
      b.CreateGEP(b.getInt8Ty(), packet, b.getInt64(12 + dim * 4));
  Value *extent = b.CreateLoad(b.getInt32Ty(), extentAt);
  return b.CreateUDiv(b.CreateAdd(extent, b.CreateSub(block, b.getInt32(1))),
                      block);
#endif
}
inline Value *readClock(IRBuilder<> &b, ArrayRef<Value *> dependencies = {}) {
  for (Value *dependency : dependencies) {
    unsigned bits = dependency->getType()->getIntegerBitWidth();
    for (unsigned shift = 0; shift < bits; shift += 32) {
      Value *word = dependency;
      if (shift)
        word = b.CreateLShr(word, b.getIntN(bits, shift));
      word = b.CreateZExtOrTrunc(word, b.getInt32Ty());
      auto *signature =
          FunctionType::get(b.getVoidTy(), {b.getInt32Ty()}, false);
      b.CreateCall(InlineAsm::get(signature, "",
#if defined(FLAGPRISM_MTHREADS_RECORDER)
                                  "R,~{memory}",
#elif defined(FLAGPRISM_HCU_RECORDER) ||                                       \
    defined(FLAGPRISM_TIANSHU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
                                  "v,~{memory}",
#else
                                  "r,~{memory}",
#endif
                                  true),
                   {word});
    }
  }
  auto *m = b.GetInsertBlock()->getModule();
#if defined(FLAGPRISM_MTHREADS_RECORDER)
  // MUSA's clock64 reads high/low/high and rereads low on rollover.
  // Use an unconditional second low read to avoid altering the kernel CFG.
  auto *type = FunctionType::get(b.getInt32Ty(), false);
  auto high = m->getOrInsertFunction("llvm.musa.memtime.hi", type);
  auto low = m->getOrInsertFunction("llvm.musa.memtime", type);
  auto *firstHigh = b.CreateCall(high);
  auto *firstLow = b.CreateCall(low);
  auto *lastHigh = b.CreateCall(high);
  auto *lastLow = b.CreateCall(low);
  auto *selectedLow =
      b.CreateSelect(b.CreateICmpEQ(firstHigh, lastHigh), firstLow, lastLow);
  return b.CreateOr(b.CreateShl(b.CreateZExt(lastHigh, b.getInt64Ty()), 32),
                    b.CreateZExt(selectedLow, b.getInt64Ty()));
#else
#ifdef FLAGPRISM_TIANSHU_RECORDER
  constexpr StringLiteral getter = "llvm.nvvm.read.ptx.sreg.clock64";
#elif defined(FLAGPRISM_AMD_RECORDER)
  constexpr StringLiteral getter = "llvm.amdgcn.s.memrealtime";
#else
  constexpr StringLiteral getter = "llvm.readcyclecounter";
#endif
  return b.CreateCall(
      m->getOrInsertFunction(getter, FunctionType::get(b.getInt64Ty(), false)));
#endif
}

} // namespace
