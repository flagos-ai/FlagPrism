// MetaX automatic compiler-level recorder. Clock and native boundaries remain
// unqualified.
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AssumptionCache.h"
#ifdef FLAGPRISM_MTHREADS_RECORDER
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#endif
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#ifdef FLAGPRISM_AMD_RECORDER
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/MDBuilder.h"
#endif
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include <algorithm>
#include <system_error>
using namespace llvm;
#if defined(FLAGPRISM_MTHREADS_RECORDER)
static constexpr const char *RecorderBackend = "mthreads";
static constexpr const char *NativePayloadBinding =
    "existing_mthreads_payload_v1";
static constexpr const char *DispatchIntrinsic = "";
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
static constexpr const char *RecorderBackend = "tianshu";
static constexpr const char *NativePayloadBinding =
    "existing_tianshu_payload_v1";
static constexpr const char *DispatchIntrinsic = "";
#elif defined(FLAGPRISM_AMD_RECORDER)
static constexpr const char *RecorderBackend = "amd";
static constexpr const char *NativePayloadBinding = "existing_amd_payload_v1";
static constexpr const char *DispatchIntrinsic = "llvm.amdgcn.dispatch.ptr";
#elif defined(FLAGPRISM_HCU_RECORDER)
static constexpr const char *RecorderBackend = "hcu";
static constexpr const char *NativePayloadBinding = "existing_hcu_payload_v1";
static constexpr const char *DispatchIntrinsic = "llvm.amdgcn.dispatch.ptr";
#else
static constexpr const char *RecorderBackend = "metax";
static constexpr const char *NativePayloadBinding = "existing_metax_payload_v1";
static constexpr const char *DispatchIntrinsic = "llvm.mxc.dispatch.ptr";
#endif
static cl::opt<std::string> Input(cl::Positional, cl::Required);
static cl::opt<std::string> Output("output", cl::Required);
static cl::opt<std::string> Manifest("manifest", cl::Required);
static cl::opt<int> ScratchArg("scratch-arg", cl::init(-1));
static cl::opt<unsigned> ProfileABI("flagtree-profile-abi", cl::init(0));
static cl::opt<bool> InventoryOnly("inventory-only", cl::init(false));
static cl::opt<std::string> EventPlanPath("event-plan", cl::init(""));
static cl::opt<bool> CompactCoreRecords("compact-core-records",
                                        cl::init(false));
static cl::opt<unsigned> DetailLevel("detail-level", cl::init(2));
static cl::opt<unsigned> LogicalBudget("max-sites", cl::init(8));
static cl::opt<bool> BatchRecords("batch-records", cl::init(false));
static cl::opt<unsigned> RecordBatchSize("record-batch-size", cl::init(1));
static cl::opt<unsigned> RecordCapacity("capacity", cl::init(512));
static cl::opt<bool> AutoCapacity("auto-capacity", cl::init(false));
static cl::opt<unsigned> ObserverActors("actors", cl::init(1));
static cl::opt<bool> GroupMatrix("group-matrix", cl::init(false));
static cl::opt<bool> CompactPrograms("compact-programs", cl::init(false));
static cl::opt<bool> BypassUnselectedPrograms("bypass-unselected-programs",
                                              cl::init(false));
struct Site {
  Instruction *call;
  Instruction *last;
  unsigned id;
  std::string kind;
  bool interval;
  Value *payload;
  unsigned members;
  uint64_t storeBytes;
  SmallVector<Instruction *> origins;
  bool deferPublication = false;
  std::string commonEvent;
};
struct Stamp {
  unsigned site;
  Value *begin;
  Value *end;
  Value *payload;
  Instruction *publicationAnchor;
};
static bool hasDataUse(Value *value, unsigned budget = 256) {
  SmallVector<Value *> work{value};
  SmallPtrSet<Value *, 32> seen;
  while (!work.empty() && budget--) {
    Value *current = work.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    for (User *user : current->users()) {
      auto *instruction = dyn_cast<Instruction>(user);
      if (!instruction)
        continue;
      if (auto *store = dyn_cast<StoreInst>(instruction)) {
        if (store->getValueOperand() == current)
          return true;
        continue;
      }
      if (isa<GetElementPtrInst, ICmpInst, BranchInst>(instruction) ||
          instruction->getType()->isPointerTy())
        continue;
      if (auto *select = dyn_cast<SelectInst>(instruction)) {
        if (select->getCondition() == current)
          continue;
      }
      if (auto *call = dyn_cast<CallBase>(instruction)) {
        if (auto *callee = call->getCalledFunction())
          if (callee->getName().contains("barrier") ||
              callee->getName().contains("cp.async") ||
              callee->getName().starts_with("llvm.assume"))
            continue;
        return true;
      }
      if (!instruction->getType()->isVoidTy())
        work.push_back(instruction);
    }
  }
  return false;
}
static std::string classifyNative(Instruction &instruction) {
  if (auto *store = dyn_cast<StoreInst>(&instruction)) {
    if (store->getPointerAddressSpace() == 3)
      return "shared_store_after";
    if (store->getPointerAddressSpace() == 1)
      return "global_store_issue_bracket";
    return {};
  }
  if (auto *load = dyn_cast<LoadInst>(&instruction)) {
    if (load->getPointerAddressSpace() == 3)
      return "shared_load_native_bracket";
    if (load->getPointerAddressSpace() == 1)
      return "global_load_issue_bracket";
    return {};
  }
  if (isa<BinaryOperator>(instruction) &&
      (instruction.getType()->isFPOrFPVectorTy() || hasDataUse(&instruction)))
    return "compute_issue_bracket";
  if (auto *atomic = dyn_cast<AtomicRMWInst>(&instruction))
    return atomic->getPointerAddressSpace() == 1
               ? "global_atomic_issue_bracket"
               : "opaque_native_issue_bracket";
  if (auto *atomic = dyn_cast<AtomicCmpXchgInst>(&instruction))
    return atomic->getPointerAddressSpace() == 1
               ? "global_atomic_issue_bracket"
               : "opaque_native_issue_bracket";
  auto *operation = dyn_cast<CallBase>(&instruction);
  if (!operation)
    return {};
  CallBase &call = *operation;
  if (auto *function = call.getCalledFunction()) {
    StringRef name = function->getName();
#ifdef FLAGPRISM_MTHREADS_RECORDER
    if (name.starts_with("llvm.musa.read.ptx.sreg.") ||
        name == "llvm.musa.memtime" || name == "llvm.musa.memtime.hi")
      return {};
    if (name.starts_with("llvm.musa.shfl."))
      return "compute_issue_bracket";
    if (name.ends_with(".mma") && (name.starts_with("llvm.musa.ffmma.") ||
                                   name.starts_with("llvm.musa.hhmma.") ||
                                   name.starts_with("llvm.musa.bfmma.") ||
                                   name.starts_with("llvm.musa.imma.") ||
                                   name.starts_with("llvm.musa.sqmma.")))
      return "matrix_issue_bracket";
    if (name == "llvm.musa.memcpy.g2s.wait" ||
        name == "llvm.musa.memcpy.g2s.wait.group" ||
        name == "llvm.musa.ldlms.cp.async.wait.group" ||
        name == "llvm.musa.lma.wait" || name == "llvm.musa.sqmma.wait" ||
        name == "llvm.musa.async.wait" ||
        name == "llvm.musa.async.arrive.wait" ||
        name == "llvm.musa.async.arrive.wait.none.phaseid" ||
        name == "llvm.musa.tme.store.read.wait")
      return "wait_bracket";
    if (name == "llvm.musa.memcpy.g2s.commit.group" ||
        name == "llvm.musa.tme.store.commit")
      return "commit_after";
    if (name == "llvm.musa.memcpy.g2s" ||
        name == "llvm.musa.memcpy.g2s.robust" ||
        name == "llvm.musa.memcpy.g2s.robust.v4" ||
        name.starts_with("llvm.musa.tme.ld."))
      return "musa_memory_copy_issue_bracket";
    if (name == "llvm.musa.syncthreads.lm" ||
        name == "llvm.musa.syncthreads.extend" ||
        name == "llvm.musa.bar.sync" || name == "llvm.musa.barrier0")
      return "cta_barrier_after";
    if (name == "llvm.musa.bar.warp.sync")
      return "warp_sync_issue_bracket";
    if (name == "llvm.musa.memory.barrier")
      return "musa_sync_issue_bracket";
#endif
#ifdef FLAGPRISM_TIANSHU_RECORDER
    if (name.starts_with("llvm.bi.load.kop."))
      return "global_load_issue_bracket";
    if (name.starts_with("llvm.bi.store.kop.") ||
        name.starts_with("llvm.bi.stp.vs.pred."))
      return "global_store_issue_bracket";
    if (name.starts_with("llvm.bi.slb.shfl."))
      return "compute_issue_bracket";
    if (name.starts_with("llvm.bi.matrix.mad."))
      return "matrix_issue_bracket";
    if (name == "llvm.bi.sl.waitcnt")
      return "wait_bracket";
    if (name == "llvm.bi.sl.barrier.alu")
      return "corex_sync_issue_bracket";
    // This instruction issues a global-to-shared copy. Its separate
    // waitcnt controls completion, and the issue interval does not certify it.
    if (name == "llvm.bi.sme.load.16x1b64.rowxfb16")
      return "corex_memory_copy_issue_bracket";
#endif
#ifdef FLAGPRISM_AMD_RECORDER
    if (name == "llvm.amdgcn.s.memrealtime" ||
        name == "llvm.amdgcn.s.memtime" ||
        name.starts_with("llvm.amdgcn.implicitarg.ptr"))
      return {};
    if (name.starts_with("llvm.amdgcn.raw.ptr.buffer.load.lds") ||
        name.starts_with("llvm.amdgcn.raw.buffer.load.lds") ||
        name.starts_with("llvm.amdgcn.global.load.lds"))
      return "amd_memory_copy_issue_bracket";
    if (name.starts_with("llvm.amdgcn.s.waitcnt") ||
        name.starts_with("llvm.amdgcn.s.wait."))
      return "wait_bracket";
    if (name.starts_with("llvm.amdgcn.s.barrier.signal"))
      return "commit_after";
    if (name.starts_with("llvm.amdgcn.s.barrier.wait"))
      return "wait_bracket";
    if (name.starts_with("llvm.amdgcn.ds.read."))
      return "shared_load_native_bracket";
    if (name.starts_with("llvm.amdgcn.ds.write."))
      return "shared_store_after";
#endif
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
    if (name.starts_with("llvm.amdgcn.workitem.") ||
        name.starts_with("llvm.amdgcn.workgroup.") ||
        name == "llvm.amdgcn.dispatch.ptr" ||
        name.starts_with("llvm.amdgcn.make.buffer.rsrc") ||
        name == "llvm.readcyclecounter")
      return {};
    if (name.starts_with("llvm.amdgcn.raw.ptr.buffer.load.") ||
        name.starts_with("llvm.amdgcn.raw.buffer.load."))
      return "global_load_issue_bracket";
    if (name.starts_with("llvm.amdgcn.raw.ptr.buffer.store.") ||
        name.starts_with("llvm.amdgcn.raw.buffer.store."))
      return "global_store_issue_bracket";
    if (name.starts_with("llvm.amdgcn.mfma.") ||
        name.starts_with("llvm.amdgcn.mmac.") ||
        name.starts_with("llvm.amdgcn.wmma."))
      return "matrix_issue_bracket";
    if (name == "llvm.amdgcn.s.barrier") {
#ifdef FLAGPRISM_HCU_RECORDER
      // A scalar rendezvous has no payload operand. Keep both counter reads
      // to expose the rendezvous span on HCU.
      return "wait_bracket";
#else
      return "cta_barrier_after";
#endif
    }
    if (name == "llvm.amdgcn.wave.barrier")
      return "warp_sync_issue_bracket";
#endif
    if (name.starts_with("llvm.mxc.thread.") ||
        name.starts_with("llvm.mxc.block.") ||
        name.starts_with("llvm.mxc.grid.") || name == "llvm.readcyclecounter")
      return {};
    if (name.starts_with("llvm.mxc.ldg."))
      return "global_load_issue_bracket";
    if (name.starts_with("llvm.mxc.stg."))
      return "global_store_issue_bracket";
    if (name.starts_with("llvm.mxc.mma.") ||
        name.starts_with("llvm.mxc.wmma.") ||
        name.starts_with("llvm.mxc.mfma."))
      return "matrix_issue_bracket";
    if (name == "llvm.mxc.barrier")
      return "metax_barrier_issue_bracket";
    if (name == "llvm.nvvm.cp.async.commit.group")
      return "commit_after";
    if (name == "llvm.nvvm.cp.async.wait.group")
      return "wait_bracket";
    if (name == "llvm.nvvm.barrier.cta.sync.aligned.all")
      return "cta_barrier_after";
    if (name == "llvm.nvvm.bar.warp.sync")
      return "warp_sync_issue_bracket";
    if (name.starts_with("llvm.nvvm.ldmatrix.")) {
      if (name == "llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16.p3" ||
          name == "llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16.p3")
        return "shared_load_issue_bracket";
      return "opaque_native_issue_bracket";
    }
    if (name.starts_with("llvm.nvvm.read.ptx.sreg.") ||
        name.starts_with("llvm.assume") || name.starts_with("llvm.lifetime.") ||
        name.starts_with("llvm.dbg."))
      return {};
    if (!function->isIntrinsic() || call.mayReadOrWriteMemory() ||
        call.mayHaveSideEffects())
      return "opaque_native_issue_bracket";
    if (call.getType()->isFPOrFPVectorTy() ||
        name.starts_with("llvm.nvvm.shfl.") ||
        (call.getType()->isIntegerTy() && hasDataUse(&call)))
      return "compute_issue_bracket";
    if (!function->isIntrinsic())
      return "opaque_native_issue_bracket";
  }
  if (auto *assembly = dyn_cast<InlineAsm>(call.getCalledOperand())) {
    StringRef text = assembly->getAsmString();
#ifdef FLAGPRISM_AMD_RECORDER
    StringRef single = text.trim();
    single.consume_back(";");
    if (!single.contains(';') && !single.contains('\n')) {
      StringRef opcode =
          single.take_until([](char c) { return c == ' ' || c == '\t'; });
      if (opcode.starts_with("v_mfma_") || opcode.starts_with("v_wmma_"))
        return "matrix_issue_bracket";
      if (opcode.starts_with("s_waitcnt") || opcode.starts_with("s_wait_"))
        return "wait_bracket";
      if (opcode == "s_barrier")
        return "cta_barrier_after";
      if (opcode.starts_with("ds_read_"))
        return "shared_load_native_bracket";
      if (opcode.starts_with("ds_write_"))
        return "shared_store_after";
      if (opcode.starts_with("buffer_load_") ||
          opcode.starts_with("global_load_") ||
          opcode.starts_with("flat_load_"))
        return single.ends_with(" lds") ? "amd_memory_copy_issue_bracket"
                                        : "global_load_issue_bracket";
      if (opcode.starts_with("buffer_store_") ||
          opcode.starts_with("global_store_") ||
          opcode.starts_with("flat_store_"))
        return "global_store_issue_bracket";
    }
#endif
    if (text == "cp.async.cg.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;" ||
        text == "cp.async.ca.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;")
      return "copy_submit_after";
    if (text.starts_with("mma.sync.") && text.count(';') == 1)
      return "matrix_issue_bracket";
    if (text.contains(".shared") || text.contains("cp.async"))
      return "opaque_native_issue_bracket";
    if (text.contains("ld.global"))
      return "global_load_issue_bracket";
    if (text.contains("st.global"))
      return "global_store_issue_bracket";
    if (text.contains("atom.global") || text.contains("red.global"))
      return "global_atomic_issue_bracket";
    return "opaque_native_issue_bracket";
  }
  return {};
}
// Prove that an integer result feeds only addressing or predicates, never
// user data. Unknown calls, data stores, escaping values and bounded-walk
// exhaustion keep the original compute classification. These are inventory
// facts for both levels; the common planner already handles bookkeeping.
static bool addressOrPredicateOnly(Value *root) {
  SmallVector<Value *> work{root};
  SmallPtrSet<Value *, 32> seen;
  unsigned budget = 512;
  while (!work.empty()) {
    if (!budget--)
      return false;
    Value *value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (Use &use : value->uses()) {
      if (!budget--)
        return false;
      auto *instruction = dyn_cast<Instruction>(use.getUser());
      if (!instruction)
        return false;
      if (auto *store = dyn_cast<StoreInst>(instruction)) {
        if (use.getOperandNo() == 0)
          return false;
        continue;
      }
      if (isa<LoadInst, BranchInst, SwitchInst>(instruction))
        continue;
      if (auto *select = dyn_cast<SelectInst>(instruction))
        if (use.getOperandNo() == 0)
          continue;
      if (auto *call = dyn_cast<CallBase>(instruction)) {
        auto *callee = call->getCalledFunction();
        if (!callee || call->getNumOperandBundles() ||
            !call->isArgOperand(&use))
          return false;
        unsigned argument = call->getArgOperandNo(&use);
        StringRef name = callee->getName();
        if (name.starts_with("llvm.dbg.") || name.starts_with("llvm.assume"))
          continue;
#ifdef FLAGPRISM_AMD_RECORDER
        if (callee->isIntrinsic()) {
          if (name.starts_with("llvm.amdgcn.make.buffer.rsrc")) {
            work.push_back(call);
            continue;
          }
          if (name.starts_with("llvm.amdgcn.raw.ptr.buffer.load.") ||
              name.starts_with("llvm.amdgcn.raw.buffer.load.") ||
              name.starts_with("llvm.amdgcn.global.load.lds"))
            continue;
          if (name.starts_with("llvm.amdgcn.raw.ptr.buffer.store.") ||
              name.starts_with("llvm.amdgcn.raw.buffer.store.")) {
            if (argument == 0)
              return false;
            continue;
          }
        }
#endif
        // Actual SDK predicator ABI: pointer, cache policy, [store data],
        // i64 predicate, then three/four boolean policy flags.
        bool load = name.starts_with("llvm.mxc.ldg.predicator.");
        bool store = name.starts_with("llvm.mxc.stg.predicator.");
        if ((load || store) && call->arg_size() == 7 &&
            call->getArgOperand(0)->getType()->isPointerTy() &&
            call->getArgOperand(0)->getType()->getPointerAddressSpace() == 1 &&
            (store ? call->getType()->isVoidTy()
                   : (call->getType()->isIntOrIntVectorTy() ||
                      call->getType()->isFPOrFPVectorTy())) &&
            call->getArgOperand(1)->getType()->isIntegerTy(32) &&
            call->getArgOperand(store ? 3 : 2)->getType()->isIntegerTy(64)) {
          bool flags = true;
          for (unsigned i = store ? 4 : 3; i < 7; ++i)
            flags &= call->getArgOperand(i)->getType()->isIntegerTy(1);
          if (!flags || (store && argument == 2))
            return false;
          continue;
        }
        if (name != "llvm.mxc.icmp.i64.i32" || call->arg_size() != 3 ||
            !call->getType()->isIntegerTy(64))
          return false;
        // A comparison is auxiliary only if all uses of its result are too.
        work.push_back(call);
        continue;
      }
      if (isa<BinaryOperator, CastInst, CmpInst, SelectInst, PHINode,
              GetElementPtrInst, ExtractElementInst, InsertElementInst,
              ShuffleVectorInst, FreezeInst>(instruction)) {
        work.push_back(instruction);
        continue;
      }
      return false;
    }
  }
  return true;
}
static std::string classify(Instruction &instruction) {
  std::string kind = classifyNative(instruction);
  if ((InventoryOnly || !EventPlanPath.empty()) &&
      kind == "compute_issue_bracket" &&
      instruction.getType()->isIntOrIntVectorTy() &&
      addressOrPredicateOnly(&instruction))
    return "bookkeeping_issue_bracket";
  return kind;
}
static Value *reg(IRBuilder<> &b, Module &m, StringRef name) {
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
// Preserve scalar bits across an opaque tied-register compiler dependency.
// This is not a hardware barrier or a final-machine ordering certificate.
static Value *computeInputFence(IRBuilder<> &b, Value *value, Value *begin) {
#ifdef FLAGPRISM_MTHREADS_RECORDER
  // MP22 stalls when LLVM assigns a live input to the empty tied assembly
  // inside a recorded control-flow region. Keep the original operand and
  // place MEMTIME at the LLVM anchor; clock() still fences live outputs.
  return value;
#else
  Type *type = value->getType();
  if (auto *vector = dyn_cast<FixedVectorType>(type)) {
    Value *result = PoisonValue::get(type);
    for (unsigned i = 0; i < vector->getNumElements(); ++i)
      result = b.CreateInsertElement(
          result, computeInputFence(b, b.CreateExtractElement(value, i), begin),
          i);
    return result;
  }
  if (!type->isIntegerTy() && !type->isFloatingPointTy())
    return value;
  unsigned bits = type->getScalarSizeInBits();
  if (!bits || bits > 64)
    return value;
  Value *input =
      type->isIntegerTy() ? value : b.CreateBitCast(value, b.getIntNTy(bits));
  if (bits == 64) {
    Value *lo =
        computeInputFence(b, b.CreateTrunc(input, b.getInt32Ty()), begin);
    Value *hi = computeInputFence(
        b, b.CreateTrunc(b.CreateLShr(input, b.getInt64(32)), b.getInt32Ty()),
        begin);
    Value *joined = b.CreateOr(
        b.CreateZExt(lo, b.getInt64Ty()),
        b.CreateShl(b.CreateZExt(hi, b.getInt64Ty()), b.getInt64(32)));
    return type->isIntegerTy() ? joined : b.CreateBitCast(joined, type);
  }
  input = b.CreateZExtOrTrunc(input, b.getInt32Ty());
  auto *signature = FunctionType::get(
      b.getInt32Ty(), {b.getInt32Ty(), b.getInt32Ty(), b.getInt32Ty()}, false);
  auto *assembly = InlineAsm::get(signature, "",
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_TIANSHU_RECORDER) ||  \
    defined(FLAGPRISM_AMD_RECORDER)
                                  "=v,0,v,v,~{memory}",
#else
                                  "=r,0,r,r,~{memory}",
#endif
                                  true);
  Value *result = b.CreateCall(
      signature, assembly,
      {input, b.CreateTrunc(begin, b.getInt32Ty()),
       b.CreateTrunc(b.CreateLShr(begin, b.getInt64(32)), b.getInt32Ty())});
  result = b.CreateTruncOrBitCast(result, b.getIntNTy(bits));
  return type->isIntegerTy() ? result : b.CreateBitCast(result, type);
#endif
}

static void appendComputeOutputs(IRBuilder<> &b, Value *value,
                                 SmallVectorImpl<Value *> &outputs) {
  Type *type = value->getType();
  if (auto *vector = dyn_cast<FixedVectorType>(type)) {
    for (unsigned i = 0; i < vector->getNumElements(); ++i)
      appendComputeOutputs(b, b.CreateExtractElement(value, i), outputs);
  } else if ((type->isIntegerTy() || type->isFloatingPointTy()) &&
             type->getScalarSizeInBits() <= 64) {
    unsigned bits = type->getScalarSizeInBits();
    Value *input =
        type->isIntegerTy() ? value : b.CreateBitCast(value, b.getIntNTy(bits));
    outputs.push_back(
        b.CreateZExtOrTrunc(input, b.getIntNTy(bits <= 16   ? 16
                                               : bits <= 32 ? 32
                                                            : 64)));
  }
}

static Value *clock(IRBuilder<> &b, unsigned site, StringRef phase,
                    ArrayRef<Value *> dependencies = {}) {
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

static json::Value retainedJSON(StringRef text) {
  auto parsed = json::parse(text);
  if (!parsed)
    report_fatal_error(Twine(toString(parsed.takeError())));
  return std::move(*parsed);
}
static json::Value sourcePosition(const DILocation *loc);
#ifdef FLAGPRISM_AMD_RECORDER
static bool isRecoverableValue(const Instruction &instruction) {
  if (auto *call = dyn_cast<CallBase>(&instruction)) {
    auto *callee = call->getCalledFunction();
    return callee && callee->isIntrinsic() && call->doesNotAccessMemory() &&
           !call->mayHaveSideEffects() && !call->isConvergent();
  }
  return isa<BinaryOperator, CastInst, CmpInst, SelectInst, ExtractElementInst,
             InsertElementInst>(instruction);
}

static const DILocalScope *withoutFileWrapper(const DILocalScope *scope) {
  while (auto *wrapper = dyn_cast<DILexicalBlockFile>(scope)) {
    if (wrapper->getDiscriminator())
      break;
    scope = wrapper->getScope();
  }
  return scope;
}

static bool sameAmdSourceFrame(const DILocation *left,
                               const DILocation *right) {
  for (; left && right;
       left = left->getInlinedAt(), right = right->getInlinedAt()) {
    if (left == right)
      return true;
    if (left->getLine() != right->getLine() ||
        left->getColumn() != right->getColumn() ||
        left->getFile() != right->getFile() ||
        withoutFileWrapper(left->getScope()) !=
            withoutFileWrapper(right->getScope()))
      return false;
  }
  return !left && !right;
}

static const DILocation *commonInlineLocation(const DILocation *left,
                                              const DILocation *right,
                                              bool allowFileWrappers) {
  for (auto *a = left; a; a = a->getInlinedAt())
    for (auto *b = right; b; b = b->getInlinedAt())
      if ((a == b || (allowFileWrappers && sameAmdSourceFrame(a, b))) &&
          a->getLine() && !a->getFilename().empty())
        return a;
  return nullptr;
}

static const DILocation *recoverAmdValueLocation(const Instruction &instruction,
                                                 bool allowFileWrappers) {
  if (instruction.getDebugLoc() || !isRecoverableValue(instruction) ||
      instruction.use_empty())
    return nullptr;
  const DILocation *common = nullptr;
  auto merge = [&](const Instruction &witness) {
    auto *location = witness.getDebugLoc().get();
    if (!location || !location->getLine() || location->getFilename().empty())
      return false;
    common = common ? commonInlineLocation(common, location, allowFileWrappers)
                    : location;
    return common != nullptr;
  };

  // Only walk source-less casts on input edges. Every input and every use
  // must still agree on a concrete source location.
  unsigned inputs = 0;
  for (const Value *operand : instruction.operands()) {
    if (isa<Constant>(operand))
      continue;
    auto *definition = dyn_cast<Instruction>(operand);
    for (unsigned depth = 0;
         depth < 4 && isa_and_nonnull<CastInst>(definition) &&
         !definition->getDebugLoc();
         ++depth)
      definition = dyn_cast<Instruction>(definition->getOperand(0));
    if (!definition || !merge(*definition))
      return nullptr;
    ++inputs;
  }
  if (!inputs)
    return nullptr;
  for (const User *user : instruction.users()) {
    auto *consumer = dyn_cast<Instruction>(user);
    if (!consumer || !merge(*consumer))
      return nullptr;
  }
  return common;
}

static void recoverAmdValueLocations(Function &function) {
  SmallVector<std::pair<Instruction *, const DILocation *>> recovered;
  for (Instruction &instruction : instructions(function))
    if (auto *location = recoverAmdValueLocation(instruction, false))
      recovered.emplace_back(&instruction, location);
  auto *provenance = MDNode::get(function.getContext(), {});
  for (auto [instruction, location] : recovered) {
    instruction->setDebugLoc(DebugLoc(location));
    instruction->setMetadata("flagprism.amd.ssa_source_recovery", provenance);
  }
}
#endif

static bool sameSourceScope(const Instruction *a, const Instruction *b) {
  auto x = sourcePosition(a->getDebugLoc().get());
  auto y = sourcePosition(b->getDebugLoc().get());
  if (!x.getAsObject() || !y.getAsObject())
    return false;
  // Exactly the public source key: normalized file, line and full inline chain.
  // Native columns remain navigation, not separate top-level source scopes.
  x.getAsObject()->erase("column");
  y.getAsObject()->erase("column");
  return x == y;
}
static bool singleSourceSpan(const Site &site) {
  return llvm::all_of(site.origins, [&](const Instruction *member) {
    return sameSourceScope(site.call, member);
  });
}
static std::string nativeRole(StringRef kind) {
#ifdef FLAGPRISM_MTHREADS_RECORDER
  if (kind == "musa_memory_copy_issue_bracket")
    return "memory_copy";
#endif
  if (kind == "corex_memory_copy_issue_bracket")
    return "memory_copy";
#ifdef FLAGPRISM_AMD_RECORDER
  if (kind == "amd_memory_copy_issue_bracket")
    return "memory_copy";
#endif
  if (kind.contains("load"))
    return "memory_read";
  if (kind.contains("store"))
    return "memory_write";
  if (kind.contains("atomic"))
    return "atomic";
  if (kind.contains("matrix"))
    return "matrix";
  if (kind == "compute_issue_bracket")
    return "compute";
  if (kind == "bookkeeping_issue_bracket")
    return "bookkeeping";
  if (kind == "copy_submit_after" || kind == "commit_after")
    return "submit";
  if (kind.contains("wait"))
    return "wait";
  if (kind.contains("barrier") || kind.contains("sync"))
    return "sync";
  if (kind == "control_checkpoint")
    return "control";
  return "unknown";
}
static json::Value sourcePosition(const DILocation *loc) {
  if (!loc || !loc->getLine() || loc->getFilename().empty())
    return nullptr;
  auto position = [](const DILocation *where) {
    std::string file = where->getFilename().str();
    if (!sys::path::is_absolute(file) && !where->getDirectory().empty())
      file = where->getDirectory().str() + "/" + file;
    return json::Object{{"file", file},
                        {"line", where->getLine()},
                        {"column", where->getColumn()}};
  };
  json::Object source = position(loc);
  json::Array chain;
  for (const DILocation *caller = loc->getInlinedAt(); caller;
       caller = caller->getInlinedAt())
    chain.push_back(position(caller));
  source["inline_chain"] = std::move(chain);
  return json::Value(std::move(source));
}
static json::Object observationInventory(Function &function,
                                         ArrayRef<Site> sites,
                                         StringRef ordinary) {
  DenseMap<Instruction *, unsigned> ids;
  DenseMap<BasicBlock *, unsigned> blocks;
  unsigned next = 0, blockID = 0;
  for (BasicBlock &block : function) {
    blocks[&block] = ++blockID;
    for (Instruction &instruction : block)
      ids[&instruction] = ++next;
  }
  json::Array operations, cfg, available;
  for (BasicBlock &block : function) {
    json::Array successorsJSON;
    for (BasicBlock *successor : successors(&block))
      successorsJSON.push_back(blocks[successor]);
    cfg.push_back(json::Object{{"id", blocks[&block]},
                               {"successors", std::move(successorsJSON)}});
    for (Instruction &instruction : block) {
      json::Array operands;
      for (Value *operand : instruction.operands())
        if (auto *definition = dyn_cast<Instruction>(operand))
          if (ids.count(definition))
            operands.push_back(ids[definition]);
      std::string primitive = instruction.getOpcodeName();
      if (auto *call = dyn_cast<CallBase>(&instruction)) {
        if (auto *callee = call->getCalledFunction())
          primitive = callee->getName().str();
        else if (auto *assembly = dyn_cast<InlineAsm>(call->getCalledOperand()))
          primitive = assembly->getAsmString();
      }
      operations.push_back(json::Object{
          {"id", ids[&instruction]},
          {"order", ids[&instruction]},
          {"block", "bb:" + std::to_string(blocks[&block])},
          {"native_primitive", primitive},
          {"native_kind", classify(instruction)},
          {"operand_instruction_ids", std::move(operands)},
#ifdef FLAGPRISM_AMD_RECORDER
          {"source_location_basis",
           instruction.getMetadata("flagprism.amd.ssa_source_recovery")
               ? "agreed_ssa_inline_ancestor"
               : "compiler_debug_location"},
#endif
          {"source", sourcePosition(instruction.getDebugLoc().get())}});
    }
  }
  for (const Site &site : sites) {
    json::Array members, fields;
    for (Instruction *member : site.origins)
      members.push_back(ids[member]);
    if (site.payload)
      fields.push_back(json::Object{{"name", "native_payload"},
                                    {"type", "u64"},
                                    {"native_binding", NativePayloadBinding}});
    std::string before = "llvm:" + std::to_string(ids[site.call]) + ":before";
    std::string after =
        "llvm:" + std::to_string(ids[site.last]) +
        (site.kind == "control_checkpoint" ? ":before" : ":after");
    std::string semantics = site.kind == "wait_bracket" ? "wait_bracket"
                            : site.interval             ? "issue"
                            : site.kind == "control_checkpoint"
                                ? "control_checkpoint"
                                : "operation_checkpoint";
    available.push_back(json::Object{
        {"id", site.id},
        {"order", ids[site.call]},
        {"end_order", ids[site.last]},
        {"block", "bb:" + std::to_string(blocks[site.call->getParent()])},
        {"control_path", json::Array{}},
        {"subject", "kernel-thread"},
        {"kind", "native"},
        {"role", nativeRole(site.kind)},
        {"semantics", semantics},
        {"begin_anchor",
         site.interval ? json::Value(before) : json::Value(nullptr)},
        {"end_anchor", after},
        {"parents", json::Array{}},
        {"source", sourcePosition(site.call->getDebugLoc().get())},
        {"payload_fields", std::move(fields)},
        {"native_kind", site.kind},
        {"single_source_native_span", singleSourceSpan(site)},
        {"instruction_ids", std::move(members)},
        {"native_member_count", site.members},
        {"access_bytes", site.storeBytes}});
  }
  auto hash = SHA256::hash(ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(ordinary.data()), ordinary.size()));
  return json::Object{
      {"schema_version", 1},
      {"backend", RecorderBackend},
      {"input_sha256", toHex(hash, true)},
      {"kernel", function.getName()},
      {"control_model", "llvm_cfg_blocks_no_fabricated_scf_ancestry"},
      {"capabilities", json::Object{{"same_source_issue_span_v1", true}}},
      {"sites", std::move(available)},
      {"operations", std::move(operations)},
      {"blocks", std::move(cfg)}};
}

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv);
  if ((InventoryOnly || !EventPlanPath.empty()) &&
      DetailLevel.getNumOccurrences()) {
    errs() << "Inventory and public event-plan entry points do not accept a "
              "detail level\n";
    return 2;
  }
  LLVMContext context;
  SMDiagnostic diagnostic;
  auto input = MemoryBuffer::getFile(Input);
  if (!input) {
    errs() << "Cannot read MetaX LLVM input\n";
    return 1;
  }
  std::string text = (*input)->getBuffer().str();
  size_t cc = 0;
#if defined(FLAGPRISM_MTHREADS_RECORDER)
  constexpr StringLiteral original = "define mtgpu_kernel ";
  constexpr StringLiteral normalized = "define ptx_kernel ";
  while ((cc = text.find(original.str(), cc)) != std::string::npos) {
    text.replace(cc, original.size(), normalized.str());
    cc += normalized.size();
  }
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
  // The external LLVM parser has no name for the SDK's kernel calling
  // convention. Normalize only its function-definition token.
  constexpr StringLiteral original = "define iluvatar_kernel ";
  while ((cc = text.find(original.str(), cc)) != std::string::npos) {
    constexpr StringLiteral normalized = "define ptx_kernel ";
    text.replace(cc, original.size(), normalized.str());
    cc += normalized.size();
  }
#elif !defined(FLAGPRISM_HCU_RECORDER) && !defined(FLAGPRISM_AMD_RECORDER)
  while ((cc = text.find("metaxgpu_kernel", cc)) != std::string::npos) {
    text.replace(cc, 15, "ptx_kernel");
    cc += 10;
  }
#endif
  auto module = parseIR(MemoryBufferRef(text, Input), diagnostic, context);
  if (!module) {
    diagnostic.print(argv[0], errs());
    return 1;
  }
  const llvm::Triple target(module->getTargetTriple());
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
  if (target.str() != "amdgcn-amd-amdhsa") {
#elif defined(FLAGPRISM_MTHREADS_RECORDER)
  if ((!target.str().empty() && target.str() != "mtgpu-mt-musa") ||
      !module->getNamedMetadata("musa.annotations")) {
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
  if (target.str() != "bi-iluvatar-ilurt") {
#else
  if (target.str() != "mxc-metax-macahca") {
#endif
    errs() << "Expected actual " << RecorderBackend << " LLVM target\n";
    return 2;
  }
  SmallVector<Function *> kernels;
  for (auto &function : *module)
    if (!function.isDeclaration() &&
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
        function.getCallingConv() == CallingConv::AMDGPU_KERNEL)
#else
        function.getCallingConv() == CallingConv::PTX_Kernel)
#endif
      kernels.push_back(&function);
  if (kernels.size() != 1) {
    errs() << "Expected one ordinary MetaX kernel\n";
    return 2;
  }
  Function &function = *kernels.front();
#ifdef FLAGPRISM_AMD_RECORDER
  recoverAmdValueLocations(function);
#endif
#ifdef FLAGPRISM_MTHREADS_RECORDER
  if (!InventoryOnly && EventPlanPath.empty()) {
    errs() << "MUSA recording requires the common observation plan\n";
    return 2;
  }
#endif
#ifdef FLAGPRISM_TIANSHU_RECORDER
  if (!InventoryOnly && EventPlanPath.empty()) {
    errs() << "CoreX recording requires the common observation plan\n";
    return 2;
  }
#endif
#if defined(FLAGPRISM_MTHREADS_RECORDER)
  std::string geometry;
  for (const MDNode *annotation :
       module->getNamedMetadata("musa.annotations")->operands()) {
    if (annotation->getNumOperands() != 3)
      continue;
    const auto *owner =
        dyn_cast_or_null<ValueAsMetadata>(annotation->getOperand(0));
    const auto *key = dyn_cast_or_null<MDString>(annotation->getOperand(1));
    const auto *value =
        mdconst::dyn_extract<ConstantInt>(annotation->getOperand(2));
    if (owner && owner->getValue() == &function && key &&
        key->getString() == "maxntidx" && value)
      geometry = std::to_string(value->getZExtValue());
  }
#else
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
  if (!InventoryOnly && EventPlanPath.empty()) {
    errs() << "HCU recording requires the common observation plan\n";
    return 2;
  }
  // Inspection happens after O3. New instrumentation uses these implicit
  // inputs, so stale negative-use attributes must not suppress their ABI.
  for (StringRef name : {"amdgpu-no-dispatch-ptr", "amdgpu-no-workgroup-id-x",
                         "amdgpu-no-workgroup-id-y", "amdgpu-no-workgroup-id-z",
                         "amdgpu-no-workitem-id-x"})
    function.removeFnAttr(name);
#endif
  if (DetailLevel == 1 && !CompactPrograms) {
    errs() << "Overview coordinate recording requires compact program slots\n";
    return 2;
  }
  if ((DetailLevel != 1 && DetailLevel != 2) || RecordCapacity < 1 ||
      RecordCapacity > 32768 || LogicalBudget < 1 || LogicalBudget > 128 ||
      !RecordBatchSize || RecordBatchSize > 32) {
    errs() << "Invalid bounded capture capacity/selection\n";
    return 2;
  }
#if defined(FLAGPRISM_HCU_RECORDER) || defined(FLAGPRISM_AMD_RECORDER)
  StringRef groupText =
      function.getFnAttribute("amdgpu-flat-work-group-size").getValueAsString();
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
  if (!function.hasFnAttribute("nvvm.reqntid")) {
    errs() << "Missing actual CoreX block dimensions\n";
    return 2;
  }
  StringRef groupText =
      function.getFnAttribute("nvvm.reqntid").getValueAsString();
#else
  StringRef groupText = function.getFnAttribute("metaxgpu-flat-work-group-size")
                            .getValueAsString();
#endif
#ifdef FLAGPRISM_TIANSHU_RECORDER
  std::string geometry = groupText.str();
#else
  auto upper = groupText.rsplit(',').second.trim();
  std::string geometry = upper.str() + ",1,1";
#endif
#endif
  StringRef blockText(geometry);
  SmallVector<StringRef> parts;
  blockText.split(parts, ',');
  uint64_t block[3] = {1, 1, 1};
  if (parts.empty() || parts.size() > 3) {
    errs() << "Missing actual block dimensions\n";
    return 2;
  }
  for (unsigned i = 0; i < parts.size(); ++i)
    if (parts[i].trim().getAsInteger(10, block[i]) || !block[i] ||
        block[i] > 1024) {
      errs() << "Invalid actual block dimensions\n";
      return 2;
    }
  uint64_t blockActors = block[0] * block[1] * block[2];
  if (!blockActors || blockActors > 1024) {
    errs() << "Invalid actual block size\n";
    return 2;
  }
  bool requiresFullFootprint = false;
  for (auto &basicBlock : function)
    for (auto &instruction : basicBlock) {
      std::string kind = classify(instruction);
      requiresFullFootprint |=
          kind == "copy_submit_after" || kind == "matrix_issue_bracket";
    }
  const uint64_t Actors = ObserverActors ? ObserverActors.getValue()
                          : requiresFullFootprint
                              ? blockActors
                              : std::min<uint64_t>(4, blockActors);
  if (!Actors || Actors > blockActors) {
    errs() << "Observer selection exceeds actual block\n";
    return 2;
  }
  const uint64_t HeaderWords = 6;
  // A complete CTA records every participating thread for dependency facts.
  // Round the physical pair allowance down to a power of two, then reserve
  // guards. Headers must not make a nominal 4 MiB pair slightly exceed 4 MiB
  // and reject a second invocation within the unchanged 8 MiB session budget.
  const uint64_t FootprintTarget = std::max<uint64_t>(
      2 * 1024 * 1024, 2 * Actors * (HeaderWords + 4 * 512) * 8);
  uint64_t FullPhysicalBudget = 2 * 1024 * 1024;
  while (FullPhysicalBudget < 8 * 1024 * 1024 &&
         2 * FullPhysicalBudget <= FootprintTarget)
    FullPhysicalBudget *= 2;
  const uint64_t CompleteFootprintBytes = FullPhysicalBudget - 128;
  const uint64_t CaptureBudgetBytes =
      requiresFullFootprint
          ? CompleteFootprintBytes
          : std::min<uint64_t>(8 * 1024 * 1024 - 128,
                               2 * Actors * (HeaderWords + 4 * 4096) * 8);
  uint64_t Capacity = RecordCapacity;
  if (AutoCapacity) {
    const uint64_t wordsPerActor = CaptureBudgetBytes / (2 * Actors * 8);
    if (!CompactPrograms || wordsPerActor < HeaderWords + 4) {
      errs() << "Automatic record budget cannot hold the selected actors\n";
      return 2;
    }
    Capacity = std::min<uint64_t>(Capacity, (wordsPerActor - HeaderWords) / 4);
  }
  const uint64_t SegmentWords = Actors * (HeaderWords + Capacity * 4);
  int scratchIndex = ScratchArg;
  if (scratchIndex < 0) {
    if (ProfileABI != 1 || function.arg_size() < 2) {
      errs() << "Reserved profile-argument ABI is not declared\n";
      return 2;
    }
    scratchIndex = function.arg_size() - 1;
  }
  if (static_cast<unsigned>(scratchIndex) >= function.arg_size()) {
    errs() << "Scratch argument outside actual signature\n";
    return 2;
  }
  Argument *scratch = function.getArg(scratchIndex);
  if (!scratch->use_empty()) {
    errs()
        << "Ordinary reserved scratch must be unused before instrumentation\n";
    return 2;
  }
  auto *pointer = dyn_cast<PointerType>(scratch->getType());
  if (!pointer || pointer->getAddressSpace() != 1) {
    errs() << "Scratch argument must be actual global pointer\n";
    return 2;
  }
  // The caller must validate this reserved ABI argument. Never infer it by
  // name.
  scratch->removeAttr(Attribute::ReadNone);
  scratch->removeAttr(Attribute::ReadOnly);
  SmallVector<Site> sites;
  json::Array inventory;
  for (auto &block : function)
    for (auto &instruction : block) {
      Instruction *call = &instruction;
      std::string kind = classify(*call);
      if (kind.empty())
        continue;
      if (kind == "unsupported_ldmatrix_geometry") {
        errs() << "Unmodeled native ldmatrix geometry\n";
        return 2;
      }
      unsigned id = sites.size() + 1;
      Value *payload = nullptr;
      uint64_t storeBytes = 0;
      if (auto *store = dyn_cast<StoreInst>(call)) {
        payload = store->getPointerOperand();
        auto bytes = module->getDataLayout().getTypeStoreSize(
            store->getValueOperand()->getType());
        if (bytes.isScalable() || bytes.getFixedValue() > 256) {
          errs() << "Unsupported actual shared store width\n";
          return 2;
        }
        storeBytes = bytes.getFixedValue();
      } else if (auto *load = dyn_cast<LoadInst>(call)) {
        payload = load->getPointerOperand();
        auto bytes = module->getDataLayout().getTypeStoreSize(load->getType());
        if (bytes.isScalable() || bytes.getFixedValue() > 256) {
          errs() << "Unsupported actual shared load width\n";
          return 2;
        }
        storeBytes = bytes.getFixedValue();
      } else if (kind == "copy_submit_after" ||
                 kind == "shared_load_issue_bracket" ||
                 kind == "wait_bracket" || kind == "cta_barrier_after" ||
                 kind == "warp_sync_issue_bracket") {
        auto *native = cast<CallBase>(call);
        // Some backends have implicit, zero-operand barriers. Their timing
        // site is valid, but there is no explicit barrier ID or mask payload.
        if (!native->arg_empty()
#ifdef FLAGPRISM_TIANSHU_RECORDER
            // A CoreX waitcnt operand encodes thresholds, not a wait-group ID.
            && kind != "wait_bracket"
#elif defined(FLAGPRISM_MTHREADS_RECORDER)
            // MUSA barrier/wait operand meanings vary by intrinsic.
            && kind != "wait_bracket" && kind != "cta_barrier_after" &&
            kind != "warp_sync_issue_bracket"
#endif
        )
          payload = native->getArgOperand(0);
      }
      bool interval = kind != "commit_after" && kind != "copy_submit_after" &&
                      kind != "cta_barrier_after" &&
                      kind != "shared_store_after";
      // For CoreX, inventory retains every matrix instruction. Any grouping
      // at level 1 is the public planner's decision over these native facts.
      const bool legacyMatrixGroup =
#if defined(FLAGPRISM_TIANSHU_RECORDER) || defined(FLAGPRISM_MTHREADS_RECORDER)
          false;
#else
          GroupMatrix && kind == "matrix_issue_bracket";
#endif
      if (DetailLevel == 2 && !sites.empty() &&
          (legacyMatrixGroup || (kind == "compute_issue_bracket" &&
                                 sites.back().last->getNextNode() == call)) &&
          sites.back().kind == kind &&
          sites.back().call->getParent() == call->getParent()) {
        sites.back().last = call;
        ++sites.back().members;
        sites.back().origins.push_back(call);
        continue;
      }
      sites.push_back(
          {call, call, id, kind, interval, payload, 1, storeBytes, {call}});
    }
  if (sites.empty()) {
    for (auto &block : function)
      if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator()))
        sites.push_back({ret,
                         ret,
                         static_cast<unsigned>(sites.size() + 1),
                         "control_checkpoint",
                         false,
                         nullptr,
                         1,
                         0,
                         {ret}});
  }
  if (InventoryOnly) {
    std::error_code error;
    raw_fd_ostream manifest(Manifest, error);
    if (error) {
      errs() << error.message();
      return 5;
    }
    manifest << formatv(
        "{0:2}\n", json::Value(observationInventory(function, sites,
                                                    (*input)->getBuffer())));
    manifest.close();
    return manifest.has_error() ? 5 : 0;
  }
  const bool commonPlan = !EventPlanPath.empty();
  std::string commonPlanText, commonInventoryText;
  bool collectSharedBase = true;
  if (commonPlan) {
    auto inventoryObject =
        observationInventory(function, sites, (*input)->getBuffer());
    raw_string_ostream inventoryStream(commonInventoryText);
    inventoryStream << formatv("{0}", json::Value(std::move(inventoryObject)));
    inventoryStream.flush();
    auto planBuffer = MemoryBuffer::getFile(EventPlanPath);
    if (!planBuffer) {
      errs() << "Cannot read event plan\n";
      return 2;
    }
    commonPlanText = (*planBuffer)->getBuffer().str();
    auto parsed = json::parse(commonPlanText);
    if (!parsed) {
      errs() << toString(parsed.takeError());
      return 2;
    }
    auto *plan = parsed->getAsObject();
    auto hash = SHA256::hash(ArrayRef<uint8_t>(
        reinterpret_cast<const uint8_t *>((*input)->getBufferStart()),
        (*input)->getBufferSize()));
    if (!plan || plan->getString("input_sha256") != toHex(hash, true) ||
        plan->getInteger("schema_version") != 1) {
      errs() << "Event plan ordinary input binding differs\n";
      return 2;
    }
    const auto *contract = plan->getObject("record_contract");
    const auto *requested =
        contract ? contract->getArray("requested_fields") : nullptr;
    if (!requested) {
      errs() << "Missing public field mask\n";
      return 2;
    }
    collectSharedBase = llvm::any_of(*requested, [](const json::Value &field) {
      return field.getAsString() == "available_payload";
    });
    auto *events = plan->getArray("events");
    if (!events || events->empty() || events->size() > 4096) {
      errs() << "Missing or unbounded public events\n";
      return 2;
    }
    DenseMap<unsigned, const Site *> native;
    DenseMap<Instruction *, unsigned> ids;
    unsigned instructionID = 0;
    for (auto &block : function)
      for (auto &instruction : block)
        ids[&instruction] = ++instructionID;
    for (const Site &site : sites)
      native[site.id] = &site;
    auto beginAnchor = [&](const Site &site) {
      return "llvm:" + std::to_string(ids[site.call]) + ":before";
    };
    auto endAnchor = [&](const Site &site) {
      return "llvm:" + std::to_string(ids[site.last]) +
             (site.kind == "control_checkpoint" ? ":before" : ":after");
    };
    SmallVector<Site> planned;
    DenseSet<unsigned> emitted, eventIDs;
    for (const json::Value &value : *events) {
      const auto *event = value.getAsObject();
      auto eventID = event ? event->getInteger("event_id") : std::nullopt;
      const auto *members = event ? event->getArray("members") : nullptr;
      const auto *fields = event ? event->getArray("payload_fields") : nullptr;
      if (!eventID || *eventID < 1 || *eventID > 4096 ||
          !eventIDs.insert(*eventID).second || !members || members->empty() ||
          !fields) {
        errs() << "Invalid public event\n";
        return 2;
      }
      SmallVector<const Site *> group;
      for (const auto &member : *members) {
        auto id = member.getAsInteger();
        if (!id || !native.count(*id) || !emitted.insert(*id).second) {
          errs() << "Unknown or duplicated public member\n";
          return 2;
        }
        group.push_back(native[*id]);
      }
      llvm::sort(group, [&](const Site *a, const Site *b) {
        return ids[a->call] < ids[b->call];
      });
      const Site &first = *group.front(), &last = *group.back();
      const bool sourcePhase = event->getString("role") == "source_phase";
      SmallVector<std::string> roles;
      for (const Site *member : group) {
        std::string role = nativeRole(member->kind);
        roles.push_back(role);
        if (member->call->getParent() != first.call->getParent() ||
            (!sourcePhase && role != nativeRole(first.kind)) ||
            member->interval != first.interval ||
            (sourcePhase && (!member->interval || !singleSourceSpan(*member) ||
                             !sameSourceScope(first.call, member->call) ||
                             (role != "compute" && role != "memory_read" &&
                              role != "memory_write")))) {
          errs() << "Public event crosses unsupported native scope\n";
          return 2;
        }
      }
      if (sourcePhase) {
        for (Instruction *at = first.call;; at = at->getNextNode()) {
          if (!at || !sameSourceScope(first.call, at)) {
            errs() << "Source phase crosses unattributed or different source "
                      "work\n";
            return 2;
          }
          if (at == last.last)
            break;
        }
        llvm::sort(roles);
        roles.erase(std::unique(roles.begin(), roles.end()), roles.end());
        const auto *declared = event->getArray("native_roles");
        if (!declared || declared->size() != roles.size() || roles.size() < 2 ||
            !fields->empty() ||
            event->getString("region_basis") !=
                "same_source_native_issue_phase" ||
            (llvm::is_contained(roles, "memory_read") &&
             llvm::is_contained(roles, "memory_write"))) {
          errs() << "Invalid public source phase roles\n";
          return 2;
        }
        for (unsigned i = 0; i < roles.size(); ++i)
          if ((*declared)[i].getAsString() != StringRef(roles[i])) {
            errs() << "Source phase roles differ from native members\n";
            return 2;
          }
        for (const Site &site : sites)
          if (ids[site.call] >= ids[first.call] &&
              ids[site.call] <= ids[last.last] &&
              !llvm::is_contained(group, &site) &&
              nativeRole(site.kind) != "bookkeeping") {
            errs() << "Source phase skips intervening native work\n";
            return 2;
          }
      }
      std::string semantics = first.kind == "wait_bracket" ? "wait_bracket"
                              : first.interval             ? "issue"
                              : first.kind == "control_checkpoint"
                                  ? "control_checkpoint"
                                  : "operation_checkpoint";
      const bool exitCheckpoint =
          event->getString("measurement") == "exit_checkpoint";
      const auto *bounds = event->getObject("region_bounds");
      const bool nullBegin =
          event->get("begin_anchor") &&
          event->get("begin_anchor")->getAsNull().has_value();
      bool validObservation;
      if (exitCheckpoint) {
        // A common-policy diagnostic projects an existing interval onto its
        // actual exit. The original extent and dependency membership survive;
        // this never renames a compute operation into a control checkpoint.
        validObservation =
            plan->getString("measurement_projection") ==
                "exit_checkpoints_diagnostic" &&
            first.interval && bounds && bounds->size() == 3 &&
            bounds->getString("begin_anchor") == beginAnchor(first) &&
            bounds->getString("end_anchor") == endAnchor(last) &&
            bounds->getString("semantics") == semantics && nullBegin &&
            event->getString("semantics") == "observer_checkpoint" &&
            fields->empty();
      } else {
        validObservation =
            !event->get("measurement") && !event->get("region_bounds") &&
            event->getString("semantics") == semantics &&
            (first.interval
                 ? event->getString("begin_anchor") == beginAnchor(first)
                 : nullBegin);
      }
      if (!validObservation || event->getString("subject") != "kernel-thread" ||
          event->getString("role") !=
              (sourcePhase ? StringRef("source_phase")
                           : StringRef(nativeRole(first.kind))) ||
          event->getString("end_anchor") != endAnchor(last)) {
        errs() << "Public anchors or semantics differ from inventory\n";
        return 2;
      }
      if (fields->size() > 1 ||
          (!fields->empty() && (!first.payload || group.size() != 1))) {
        errs() << "Unsupported public payload selection\n";
        return 2;
      }
      if (!fields->empty()) {
        const auto *field = fields->front().getAsObject();
        if (!field || field->getString("name") != "native_payload" ||
            field->getString("type") != "u64" ||
            field->getString("native_binding") != NativePayloadBinding) {
          errs() << "Unknown public payload binding\n";
          return 2;
        }
      }
      Site site = first;
      if (sourcePhase)
        site.kind = "source_phase_issue_bracket";
      site.interval = exitCheckpoint ? false : first.interval;
      site.last = last.last;
      site.id = *eventID;
      site.payload = fields->empty() ? nullptr : first.payload;
      site.storeBytes = fields->empty() ? 0 : first.storeBytes;
      site.origins.clear();
      // Retain intervening native definitions as dependency evidence. Public
      // scope checks prohibit crossing a block, branch or loop boundary.
      for (Instruction *member = first.call;; member = member->getNextNode()) {
        site.origins.push_back(member);
        if (member == last.last)
          break;
        if (!member->getNextNode()) {
          errs() << "Unreachable public endpoint\n";
          return 2;
        }
      }
      site.members = site.origins.size();
      raw_string_ostream eventStream(site.commonEvent);
      eventStream << formatv("{0}", value);
      eventStream.flush();
      planned.push_back(std::move(site));
    }
    sites = std::move(planned);
  }
  // This is a recorder capability over the public field contract, independent
  // of the planner's level. Physical slots, capacities and observer selection
  // remain unchanged; payload-bearing or strided multi-actor codecs fall back.
  const bool compactCore =
      CompactCoreRecords && commonPlan && !collectSharedBase && Actors == 1 &&
      llvm::all_of(sites, [](const Site &site) { return !site.payload; });
  DominatorTree sourceDominators(function);
  PostDominatorTree sourcePostDominators(function);
  // Overview groups scalarized native operations by execution role and source
  // computation, within one basic block. It never merges across a branch or
  // loop backedge, and retains every classified operation in a stage.
  if (!commonPlan && DetailLevel == 1) {
    SmallVector<Site> phases;
    auto sourceLoc = [](Instruction *instruction) -> const DILocation * {
      const DILocation *loc = instruction->getDebugLoc().get();
      while (loc && loc->getInlinedAt())
        loc = loc->getInlinedAt();
      return loc && loc->getLine() && !loc->getFilename().empty() ? loc
                                                                  : nullptr;
    };
    auto sameSource = [&](Instruction *a, Instruction *b) {
      const DILocation *x = sourceLoc(a), *y = sourceLoc(b);
      if (!x && !y)
        return classify(*a) == classify(*b);
      return x && y && x->getLine() == y->getLine() &&
             x->getFilename() == y->getFilename() &&
             x->getDirectory() == y->getDirectory();
    };
    for (Site &site : sites) {
      bool merge = !phases.empty() &&
                   phases.back().call->getParent() == site.call->getParent() &&
                   sameSource(phases.back().call, site.call);
      if (merge) {
        phases.back().last = site.last;
        phases.back().members += site.members;
        phases.back().origins.append(site.origins);
      } else {
        site.id = phases.size() + 1;
        phases.push_back(std::move(site));
      }
    }
    SmallVector<Site> regions;
    for (unsigned i = 0; i < phases.size();) {
      unsigned end = i + 1;
      while (end < phases.size() &&
             sameSource(phases[i].call, phases[end].call))
        ++end;
      Instruction *first = phases[i].call, *last = phases[end - 1].last;
      bool closedRegion =
          sourceDominators.dominates(first, last) &&
          sourcePostDominators.dominates(last->getParent(), first->getParent());
      // Dominance alone does not prove that lexical block order matches the
      // executed region. Reject exits into blocks outside this source run and
      // internal backedges: a loop needs its own dynamic phase occurrences.
      SmallPtrSet<BasicBlock *, 32> lexicalBlocks;
      bool inRange = false;
      for (BasicBlock &block : function) {
        if (&block == first->getParent())
          inRange = true;
        if (inRange)
          lexicalBlocks.insert(&block);
        if (&block == last->getParent())
          break;
      }
      SmallVector<BasicBlock *> pending{first->getParent()};
      SmallPtrSet<BasicBlock *, 32> visited;
      while (closedRegion && !pending.empty()) {
        BasicBlock *block = pending.pop_back_val();
        if (!lexicalBlocks.contains(block)) {
          closedRegion = false;
          break;
        }
        if (!visited.insert(block).second || block == last->getParent())
          continue;
        for (BasicBlock *successor : successors(block)) {
          if (sourceDominators.dominates(successor, block)) {
            closedRegion = false;
            break;
          }
          pending.push_back(successor);
        }
      }
      if (closedRegion) {
        DenseMap<BasicBlock *, unsigned> incoming;
        for (BasicBlock *block : visited)
          incoming[block] = 0;
        for (BasicBlock *block : visited)
          if (block != last->getParent())
            for (BasicBlock *successor : successors(block))
              if (visited.contains(successor))
                ++incoming[successor];
        SmallVector<BasicBlock *> ready;
        for (auto &entry : incoming)
          if (entry.second == 0)
            ready.push_back(entry.first);
        unsigned emitted = 0;
        while (!ready.empty()) {
          BasicBlock *block = ready.pop_back_val();
          ++emitted;
          if (block == last->getParent())
            continue;
          for (BasicBlock *successor : successors(block))
            if (visited.contains(successor) && --incoming[successor] == 0)
              ready.push_back(successor);
        }
        closedRegion = emitted == visited.size();
      }
      if (end > i + 1 && closedRegion) {
        Site region = std::move(phases[i]);
        region.last = last;
        regions.push_back(std::move(region));
        i = end;
      } else {
        regions.push_back(std::move(phases[i++]));
      }
    }
    for (Site &phase : regions) {
      phase.id = &phase - regions.data() + 1;
      phase.origins.clear();
      bool active = false, done = false;
      for (BasicBlock &block : function) {
        for (Instruction &member : block) {
          if (&member == phase.call)
            active = true;
          if (active)
            phase.origins.push_back(&member);
          if (&member == phase.last) {
            done = true;
            break;
          }
        }
        if (done)
          break;
      }
      phase.members = phase.origins.size();
      // A source phase retains a real after checkpoint with output
      // dependencies. It does not measure phase completion, exclusive cost, or
      // engine busy time, and no interval is synthesized between adjacent
      // checkpoints.
      if (!isa<ReturnInst>(phase.call)) {
        phase.kind = "compute_issue_bracket";
        phase.interval = false;
      }
      phase.payload = nullptr;
      phase.storeBytes = 0;
    }
    sites = std::move(regions);
  }
  // An acyclic block executes at most once per program. Keep those exact
  // checkpoint reads in scalar SSA state until the return, avoiding global
  // recorder writes before the kernel's own synchronization. Cyclic regions
  // retain the bounded streaming path and every dynamic occurrence.
  if (!commonPlan && DetailLevel == 1) {
    SmallPtrSet<BasicBlock *, 32> cyclic;
    for (auto iterator = scc_begin(&function); !iterator.isAtEnd();
         ++iterator) {
      const auto &component = *iterator;
      bool cycle = component.size() > 1;
      if (!cycle)
        for (BasicBlock *successor : successors(component.front()))
          cycle |= successor == component.front();
      if (cycle)
        for (BasicBlock *block : component)
          cyclic.insert(block);
    }
    unsigned deferred = 0;
    constexpr unsigned DeferredCheckpointLimit = 8;
    for (Site &site : sites) {
      bool acyclic = !llvm::any_of(site.origins, [&](Instruction *member) {
        return cyclic.contains(member->getParent());
      });
      site.deferPublication = acyclic && deferred < DeferredCheckpointLimit;
      deferred += site.deferPublication;
    }
  }
  // Snapshot all available ordinary LLVM/source structure before recording.
  // Contained address/control instructions are statically summarized, not
  // assigned an invented exclusive duration. Noncontained instructions remain
  // explicit as unobserved structure in the inventory.
  json::Array sourceInventory;
  unsigned instructionID = 0, blockID = 0;
  DenseMap<BasicBlock *, unsigned> blockIDs;
  for (BasicBlock &block : function)
    blockIDs[&block] = ++blockID;
  blockID = 0;
  for (BasicBlock &block : function) {
    ++blockID;
    for (Instruction &instruction : block) {
      json::Object row{{"instruction_id", ++instructionID},
                       {"basic_block_id", blockID},
                       {"native_operation", instruction.getOpcodeName()},
                       {"kind", classify(instruction)},
                       {"coverage", "unobserved_structure"}};
      if (instruction.isTerminator()) {
        json::Array targets;
        for (BasicBlock *successor : successors(&block))
          targets.push_back(blockIDs[successor]);
        row["successor_basic_block_ids"] = std::move(targets);
      }
      if (auto *phi = dyn_cast<PHINode>(&instruction)) {
        json::Array predecessors;
        for (BasicBlock *incoming : phi->blocks())
          predecessors.push_back(blockIDs[incoming]);
        row["incoming_basic_block_ids"] = std::move(predecessors);
      }
      if (auto loc = instruction.getDebugLoc()) {
        row["file"] = loc->getFilename();
        row["directory"] = loc->getDirectory();
        row["line"] = loc.getLine();
        row["column"] = loc.getCol();
      }
      if (auto *call = dyn_cast<CallBase>(&instruction))
        if (auto *callee = call->getCalledFunction())
          row["native_operation"] = callee->getName();
      for (const Site &site : sites) {
        bool inside = llvm::is_contained(site.origins, &instruction);
        if (inside) {
          row["phase_id"] = site.id;
          row["deferred_publication"] = site.deferPublication;
          row["coverage"] = "summarized_by_phase";
          break;
        }
      }
      sourceInventory.push_back(std::move(row));
    }
  }
  StringSet<> optionalKeys;
  SmallVector<std::string> keys;
  auto optional = [](const Site &site) {
    return StringRef(site.kind).starts_with("global_") ||
           site.kind == "compute_issue_bracket" ||
           site.kind == "opaque_native_issue_bracket";
  };
  auto sourceKey = [](const Site &site) {
    std::string key = site.kind;
    if (auto loc = site.call->getDebugLoc())
      key += ":" + loc->getFilename().str() + ":" +
             std::to_string(loc.getLine()) + ":" + std::to_string(loc.getCol());
    return key;
  };
  for (const Site &site : sites)
    if (optional(site)) {
      std::string key = sourceKey(site);
      if (optionalKeys.insert(key).second)
        keys.push_back(key);
    }
  StringSet<> chosen;
  unsigned keep = std::min<unsigned>(LogicalBudget, keys.size());
  for (unsigned i = 0; i < keep; ++i)
    chosen.insert(keys[keep == 1 ? 0
                                 : static_cast<size_t>(i) * (keys.size() - 1) /
                                       (keep - 1)]);
  SmallVector<Site> selected;
  json::Array unselected;
  for (const Site &site : sites) {
    if (commonPlan || DetailLevel == 1 || !optional(site) ||
        chosen.contains(sourceKey(site)))
      selected.push_back(site);
    else
      unselected.push_back(json::Object{{"site_id", site.id},
                                        {"kind", site.kind},
                                        {"reason", "logical_site_budget"}});
  }
  sites = std::move(selected);
  for (json::Value &entry : sourceInventory)
    if (auto *row = entry.getAsObject())
      if (auto phase = row->getInteger("phase_id"))
        if (!llvm::any_of(sites,
                          [&](const Site &site) { return site.id == *phase; }))
          (*row)["coverage"] = "unobserved_logical_site_budget";
  // Keep user navigation in the manifest before assigning separate final-code
  // origin locations. Apply them only after inserting the recorder so clock
  // and logger instructions do not inherit an original operation's marker.
  SmallVector<std::pair<Instruction *, DebugLoc>> nativeOrigins;
  unsigned nextOrigin = 1;
  auto *originFile =
      DIFile::get(context, "__flagprism_native_origin_v1__", ".");
  for (const Site &site : sites) {
    const Instruction &instruction = *site.call;
    unsigned id = site.id;
    const std::string &kind = site.kind;
    bool interval = site.interval;
    json::Object row{{"site_id", id},
                     {"kind", kind},
                     {"record_semantics", interval
                                              ? "observer_issue_bracket"
                                              : "observer_checkpoint_after"}};
    if (auto location = instruction.getDebugLoc()) {
      row["line"] = location.getLine();
      row["column"] = location.getCol();
      row["file"] = location->getFilename();
      row["directory"] = location->getDirectory();
    }
    if (commonPlan) {
      row["common_event"] = retainedJSON(site.commonEvent);
      row["duration_semantics"] =
          "public_inventory_declared_observer_semantics";
    }
    row["member_count"] = site.members;
    row["detail_level"] = DetailLevel.getValue();
    row["phase_id"] = site.id;
    row["deferred_publication"] = site.deferPublication;
    row["phase_name"] = kind;
    if (!commonPlan && DetailLevel == 1) {
      StringSet<> roles;
      std::string name;
      for (Instruction *member : site.origins) {
        std::string role = classify(*member);
        if (!role.empty() && roles.insert(role).second) {
          if (!name.empty())
            name += "+";
          name += role;
        }
      }
      row["phase_name"] = name;
      const DILocation *loc = site.call->getDebugLoc().get();
      while (loc && loc->getInlinedAt())
        loc = loc->getInlinedAt();
      if (loc) {
        row["line"] = loc->getLine();
        row["column"] = loc->getColumn();
        row["file"] = loc->getFilename();
        row["directory"] = loc->getDirectory();
      }
    }
    row["aggregation_scope"] =
        "each_dynamic_execution_in_selected_program_and_thread";
    row["duration_semantics"] =
        commonPlan         ? "public_inventory_declared_observer_semantics"
        : DetailLevel == 1 ? "compiler_ordered_phase_after_checkpoint"
                           : "observer_issue_envelope_not_engine_busy_or_"
                             "member_exclusive_time";
    json::Array members;
#ifdef FLAGPRISM_AMD_RECORDER
    const bool entirelyUnlinked =
        llvm::none_of(site.origins, [](const Instruction *member) {
          auto location = member->getDebugLoc();
          return location && location.getLine() &&
                 !location->getFilename().empty();
        });
#endif
    for (Instruction *member : site.origins) {
      json::Object origin;
      const DILocation *navigation = member->getDebugLoc().get();
#ifdef FLAGPRISM_AMD_RECORDER
      // Add only navigation after choosing the events. Keep planner input,
      // timing boundaries and the original LLVM debug metadata unchanged.
      if (!navigation && entirelyUnlinked) {
        navigation = recoverAmdValueLocation(*member, true);
        if (navigation)
          origin["source_location_basis"] =
              "agreed_ssa_inline_ancestor_file_wrapper_equivalence";
      }
#endif
      if (navigation) {
        origin["line"] = navigation->getLine();
        origin["column"] = navigation->getColumn();
        origin["file"] = navigation->getFilename();
        origin["directory"] = navigation->getDirectory();
      }
      if (auto *call = dyn_cast<CallBase>(member)) {
        if (auto *function = call->getCalledFunction())
          origin["native_operation"] = function->getName();
        else if (auto *assembly = dyn_cast<InlineAsm>(call->getCalledOperand()))
          origin["native_operation"] = assembly->getAsmString();
      } else
        origin["native_operation"] = member->getOpcodeName();
      if (auto location = member->getDebugLoc()) {
        if (nextOrigin > 65535) {
          errs() << "Native source-origin location budget exceeded\n";
          return 3;
        }
        auto *scope = DILexicalBlockFile::get(context, location->getScope(),
                                              originFile, 0);
        auto *marked = DILocation::get(context, nextOrigin, 1, scope,
                                       location->getInlinedAt());
        origin["native_origin_marker"] =
            json::Object{{"version", 1},
                         {"file", "__flagprism_native_origin_v1__"},
                         {"line", nextOrigin},
                         {"column", 1},
                         {"status", "compiler_location_assigned"}};
        nativeOrigins.push_back({member, DebugLoc(marked)});
        ++nextOrigin;
      } else {
        origin["native_origin_marker"] = json::Object{
            {"version", 1}, {"status", "unavailable_no_debug_scope"}};
      }
      members.push_back(std::move(origin));
    }
    row["members"] = std::move(members);
    if (site.payload && kind == "copy_submit_after") {
      row["payload_encoding"] =
          Actors == 1 ? "absolute_shared_address_u64"
                      : "absolute_shared_address_u32_source_valid_bytes_u32";
      row["destination_bytes"] = 16;
    }
    if (site.payload && (kind == "shared_store_after" ||
                         kind == "shared_load_native_bracket")) {
      row["payload_encoding"] = "absolute_shared_address_u32_access_bytes_u32";
      row["access_bytes"] = site.storeBytes;
      row["destination_bytes"] = site.storeBytes;
    }
    inventory.push_back(std::move(row));
  }
  if (sites.empty() || sites.size() > 4096) {
    errs() << "No supported sites or selection budget exceeded\n";
    return 2;
  }
#ifdef FLAGPRISM_MTHREADS_RECORDER
  // MP22 can miscompile live recurrence values across an empty inline-asm
  // dependency. The failure can flow out of the loop into output stores.
  // Keep the common LLVM anchors and planner; omit the additional register
  // dependencies only in functions with a runtime-dependent loop count.
  LoopInfo nativeLoops(sourceDominators);
  AssumptionCache nativeAssumptions(function);
  TargetLibraryInfoImpl libraryImpl(target);
  TargetLibraryInfo library(libraryImpl);
  ScalarEvolution evolution(function, library, nativeAssumptions,
                            sourceDominators, nativeLoops);
  bool runtimeLoop = false;
  SmallVector<Loop *, 8> pendingLoops(nativeLoops.begin(), nativeLoops.end());
  while (!pendingLoops.empty()) {
    Loop *loop = pendingLoops.pop_back_val();
    if (!isa<SCEVConstant>(evolution.getBackedgeTakenCount(loop))) {
      runtimeLoop = true;
      break;
    }
    pendingLoops.append(loop->begin(), loop->end());
  }
#endif
  // The capture contract already selects entire programs uniformly. Preserve
  // an untouched execution path for programs that never publish observations;
  // do not predicate individual threads across collective kernel operations.
  Function *unobserved = nullptr;
  if (CompactPrograms && BypassUnselectedPrograms) {
    ValueToValueMapTy originalValues;
    unobserved = CloneFunction(&function, originalValues);
    unobserved->setName(function.getName() + ".unobserved");
    // CloneFunction creates a distinct DISubprogram. Its instructions will be
    // moved into the original kernel, so discard only this unobserved copy's
    // debug records; the observed path and its source map remain untouched.
    stripDebugInfo(*unobserved);
  }
  Instruction *entry = &*function.getEntryBlock().getFirstInsertionPt();
  IRBuilder<> init(entry);
  Instruction *programBoundary = nullptr;
#ifdef FLAGPRISM_AMD_RECORDER
  const bool separateSelection = unobserved && commonPlan;
  if (separateSelection)
    programBoundary = init.CreateCall(InlineAsm::get(
        FunctionType::get(init.getVoidTy(), false), "", "", true));
  IRBuilder<> selection(programBoundary ? programBoundary : entry);
#else
  IRBuilder<> &selection = init;
#endif
  IntegerType *recordIndexType = init.getInt64Ty();
#ifdef FLAGPRISM_AMD_RECORDER
  // Compact storage has two slots, at most 1024 observers and at most
  // 32768 records. The largest addressable word index fits signed i32.
  if (CompactPrograms)
    recordIndexType = init.getInt32Ty();
#endif
  auto index = [&](uint64_t value) {
    return ConstantInt::get(recordIndexType, value);
  };
  auto *lost =
      init.CreateAlloca(init.getInt1Ty(), nullptr, "flagprism.late.lost");
  init.CreateStore(init.getFalse(), lost);
  auto *ordinal =
      init.CreateAlloca(recordIndexType, nullptr, "flagprism.late.ordinal");
  init.CreateStore(index(0), ordinal);
  Value *tx = reg(init, *module, "llvm.nvvm.read.ptx.sreg.tid.x");
  Value *ty = reg(init, *module, "llvm.nvvm.read.ptx.sreg.tid.y");
  Value *tz = reg(init, *module, "llvm.nvvm.read.ptx.sreg.tid.z");
  Value *ntx = reg(init, *module, "llvm.nvvm.read.ptx.sreg.ntid.x");
  Value *nty = reg(init, *module, "llvm.nvvm.read.ptx.sreg.ntid.y");
  Value *actorIndex = init.CreateZExt(
      init.CreateAdd(
          tx, init.CreateMul(ntx, init.CreateAdd(ty, init.CreateMul(nty, tz)))),
      init.getInt64Ty());
  Value *actor = init.CreateICmpULT(actorIndex, init.getInt64(Actors));
  Value *x = reg(selection, *module, "llvm.nvvm.read.ptx.sreg.ctaid.x"),
        *y = reg(selection, *module, "llvm.nvvm.read.ptx.sreg.ctaid.y"),
        *z = reg(selection, *module, "llvm.nvvm.read.ptx.sreg.ctaid.z");
  // Select corner programs without reconstructing a linear identity for
  // every unobserved program. The unchanged linear header is materialized
  // only by selected actors at publication. Both public levels use this path.
  const bool deferredProgramIdentity = commonPlan && CompactPrograms;
  Value *nx = nullptr, *ny = nullptr;
  Value *program = init.getInt64(0);
  if (DetailLevel == 2 && !deferredProgramIdentity) {
    nx = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.x");
    ny = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.y");
    program = init.CreateAdd(
        init.CreateZExt(x, init.getInt64Ty()),
        init.CreateMul(
            init.CreateZExt(nx, init.getInt64Ty()),
            init.CreateAdd(
                init.CreateZExt(y, init.getInt64Ty()),
                init.CreateMul(init.CreateZExt(ny, init.getInt64Ty()),
                               init.CreateZExt(z, init.getInt64Ty())))));
  }
  auto *sharedSymbol = module->getNamedGlobal("global_smem");
  if ((!sharedSymbol || sharedSymbol->getAddressSpace() != 3) &&
      llvm::any_of(sites, [](const Site &site) {
        return StringRef(site.kind).starts_with("shared_") ||
               site.kind == "copy_submit_after";
      })) {
    errs() << "Missing actual compiler dynamic-shared symbol\n";
    return 2;
  }
  Value *sharedBase = sharedSymbol && collectSharedBase
                          ? init.CreatePtrToInt(sharedSymbol, init.getInt64Ty())
                          : init.getInt64(0);
  Value *physicalProgram = init.CreateZExt(program, init.getInt64Ty());
  Value *programSelected = init.getTrue();
  if (CompactPrograms) {
    Value *first;
    if ((!commonPlan && DetailLevel == 1) || deferredProgramIdentity) {
      first = selection.CreateICmpEQ(
          selection.CreateOr(selection.CreateOr(x, y), z),
          selection.getInt32(0));
#if defined(FLAGPRISM_TIANSHU_RECORDER) || defined(FLAGPRISM_MTHREADS_RECORDER)
      Value *last = init.getTrue();
      Value *coordinates[] = {x, y, z};
      const char *extentRegisters[] = {"llvm.nvvm.read.ptx.sreg.nctaid.x",
                                       "llvm.nvvm.read.ptx.sreg.nctaid.y",
                                       "llvm.nvvm.read.ptx.sreg.nctaid.z"};
      for (unsigned dim = 0; dim < 3; ++dim) {
        auto *extent = reg(init, *module, extentRegisters[dim]);
        last = init.CreateAnd(
            last, init.CreateICmpEQ(coordinates[dim],
                                    init.CreateSub(extent, init.getInt32(1))));
      }
#else
      Value *packet = selection.CreateCall(module->getOrInsertFunction(
          DispatchIntrinsic,
          FunctionType::get(PointerType::get(context, 4), false)));
      Value *last = selection.getTrue();
      Value *coordinates[] = {x, y, z};
#ifdef FLAGPRISM_AMD_RECORDER
      Value *selectBlockX =
          separateSelection
              ? reg(selection, *module, "llvm.nvvm.read.ptx.sreg.ntid.x")
              : ntx;
#else
      Value *selectBlockX = ntx;
#endif
      Value *dimensions[] = {selectBlockX, nty, selection.getInt32(1)};
      for (unsigned dim = 0; dim < 3; ++dim) {
        Value *extentAt = selection.CreateGEP(selection.getInt8Ty(), packet,
                                              selection.getInt64(12 + dim * 4));
        Value *extent = selection.CreateZExt(
            selection.CreateLoad(selection.getInt32Ty(), extentAt),
            selection.getInt64Ty());
        Value *upper = selection.CreateMul(
            selection.CreateAdd(
                selection.CreateZExt(coordinates[dim], selection.getInt64Ty()),
                selection.getInt64(1)),
            selection.CreateZExt(dimensions[dim], selection.getInt64Ty()));
        last =
            selection.CreateAnd(last, selection.CreateICmpUGE(upper, extent));
      }
#endif
      programSelected = selection.CreateOr(first, last);
      // Only selected corners need physical record slots. Legacy coarse
      // packs coordinates; common plans publish an exact linear ID below.
      physicalProgram =
          init.CreateSelect(first, init.getInt64(0), init.getInt64(1));
      if (!deferredProgramIdentity) {
        program =
            init.CreateOr(init.CreateZExt(x, init.getInt64Ty()),
                          init.CreateShl(init.CreateZExt(y, init.getInt64Ty()),
                                         init.getInt64(32)));
        sharedBase = init.CreateZExt(z, init.getInt64Ty());
      }
    } else {
      Value *nz = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.z");
      Value *total = init.CreateMul(
          init.CreateZExt(nx, init.getInt64Ty()),
          init.CreateMul(init.CreateZExt(ny, init.getInt64Ty()),
                         init.CreateZExt(nz, init.getInt64Ty())));
      programSelected = init.CreateOr(
          init.CreateICmpEQ(physicalProgram, init.getInt64(0)),
          init.CreateICmpEQ(physicalProgram,
                            init.CreateSub(total, init.getInt64(1))));
      physicalProgram = init.CreateSelect(
          init.CreateICmpEQ(physicalProgram, init.getInt64(0)),
          init.getInt64(0), init.getInt64(1));
    }
    actor = init.CreateAnd(actor, programSelected);
  }
  Value *publishedActorIndex = actorIndex;
#ifdef FLAGPRISM_AMD_RECORDER
  // Each publication is dominated by actorIndex < Actors. For a single
  // actor the address and persisted ID are scalar constants on that edge.
  if (Actors == 1)
    publishedActorIndex = init.getInt64(0);
#endif
  Value *base =
      init.CreateMul(init.CreateZExtOrTrunc(physicalProgram, recordIndexType),
                     index(SegmentWords));
  auto address = [&](IRBuilder<> &b, Value *offset) {
    return b.CreateGEP(
        b.getInt64Ty(), scratch,
        b.CreateAdd(base, b.CreateAdd(b.CreateMul(b.CreateZExtOrTrunc(
                                                      offset, recordIndexType),
                                                  index(Actors)),
                                      b.CreateZExtOrTrunc(publishedActorIndex,
                                                          recordIndexType))));
  };
  auto publishCore = [&](IRBuilder<> &writer, Value *offset, unsigned site,
                         Value *begin, Value *end) {
    Value *delta = writer.CreateSub(end, begin);
    Value *fits = writer.CreateAnd(
        writer.CreateICmpUGE(end, begin),
        writer.CreateICmpULE(delta, writer.getInt64(0xffffffff)));
    Value *escape = writer.CreateNot(fits);
    Value *tag = writer.CreateOr(
        writer.CreateSelect(fits, delta, writer.getInt64(0)),
        writer.CreateOr(
            writer.getInt64(uint64_t(site) << 32),
            writer.CreateShl(writer.CreateZExt(escape, writer.getInt64Ty()),
                             writer.getInt64(48))));
    Value *packed =
        PoisonValue::get(FixedVectorType::get(writer.getInt64Ty(), 2));
    packed = writer.CreateInsertElement(packed, begin, uint64_t(0));
    packed = writer.CreateInsertElement(packed, tag, 1);
    writer.CreateStore(packed, address(writer, offset))->setAlignment(Align(8));
    Instruction *continuation = &*writer.GetInsertPoint();
    auto *escapeTerm = SplitBlockAndInsertIfThen(escape, continuation, false);
    IRBuilder<> full(escapeTerm);
    Value *extension =
        PoisonValue::get(FixedVectorType::get(full.getInt64Ty(), 2));
    extension = full.CreateInsertElement(extension, end, uint64_t(0));
    extension = full.CreateInsertElement(extension, full.getInt64(0), 1);
    full.CreateStore(extension, address(full, full.CreateAdd(offset, index(2))))
        ->setAlignment(Align(8));
    writer.SetInsertPoint(continuation);
  };
  if (unobserved && !programBoundary)
    programBoundary = init.CreateCall(InlineAsm::get(
        FunctionType::get(init.getVoidTy(), false), "", "", true));
  struct PendingCheckpoint {
    AllocaInst *tick, *index, *valid;
  };
  MapVector<unsigned, PendingCheckpoint> pendingCheckpoints;
  SmallVector<AllocaInst *> deferredAllocas;
  for (const Site &site : sites)
    if (site.deferPublication) {
      auto *tick = init.CreateAlloca(init.getInt64Ty());
      auto *savedIndex = init.CreateAlloca(recordIndexType);
      auto *valid = init.CreateAlloca(init.getInt1Ty());
      init.CreateStore(init.getInt64(0), tick);
      init.CreateStore(index(0), savedIndex);
      init.CreateStore(init.getFalse(), valid);
      pendingCheckpoints.insert({site.id, {tick, savedIndex, valid}});
      deferredAllocas.append({tick, savedIndex, valid});
    }
  MapVector<BasicBlock *, SmallVector<Stamp>> batches;
  for (Site &site : sites) {
    IRBuilder<> before(site.call);
    Value *begin = site.interval ? clock(before, site.id, "entry") : nullptr;
    SmallPtrSet<Instruction *, 32> computeMembers, phaseDefinitions;
    if (site.kind == "compute_issue_bracket" ||
        site.kind == "bookkeeping_issue_bracket" ||
        site.kind == "source_phase_issue_bracket") {
      for (Instruction *member : site.origins) {
        phaseDefinitions.insert(member);
        if (site.kind != "source_phase_issue_bracket" ||
            (!member->getType()->isVoidTy() &&
             !member->getType()->isPointerTy() &&
             !member->mayReadOrWriteMemory()))
          computeMembers.insert(member);
      }
      for (Instruction *member : site.origins) {
        if (!site.interval || isa<PHINode>(member) ||
            !computeMembers.contains(member))
          continue;
        unsigned limit = isa<CallBase>(member)
                             ? cast<CallBase>(member)->arg_size()
                             : member->getNumOperands();
        for (unsigned i = 0; i < limit; ++i) {
          Value *input = member->getOperand(i);
          if (isa<Constant>(input) ||
              phaseDefinitions.contains(dyn_cast<Instruction>(input)) ||
              (DetailLevel == 1 && isa<Instruction>(input) &&
               !sourceDominators.dominates(cast<Instruction>(input),
                                           site.call)))
            continue;
          member->setOperand(i, computeInputFence(before, input, begin));
        }
      }
    }
    Instruction *next = site.kind == "control_checkpoint"
                            ? site.last
                            : site.last->getNextNode();
    if (!next) {
      errs() << "Unsupported terminator call\n";
      return 3;
    }
    IRBuilder<> after(next);
    SmallVector<Value *> computeOutputs;
#ifdef FLAGPRISM_MTHREADS_RECORDER
    if (!runtimeLoop)
#endif
      for (Instruction *member : site.origins) {
        if (computeMembers.contains(member) &&
            (DetailLevel == 2 || sourceDominators.dominates(member, next)) &&
            llvm::any_of(member->users(), [&](User *user) {
              return !computeMembers.contains(dyn_cast<Instruction>(user));
            }))
          appendComputeOutputs(after, member, computeOutputs);
      }
    Value *end = clock(after, site.id, "exit", computeOutputs);
    if (!begin)
      begin = end;
    Value *payload = after.getInt64(0);
    if (site.payload) {
      if (site.payload->getType()->isPointerTy())
        payload = after.CreatePtrToInt(site.payload, after.getInt64Ty());
      else if (site.payload->getType()->isIntegerTy())
        payload = after.CreateZExtOrTrunc(site.payload, after.getInt64Ty());
      else {
        errs() << "Unsupported actual site payload\n";
        return 3;
      }
    }
    if (site.payload && Actors != 1 && site.kind == "copy_submit_after") {
      auto *copy = cast<CallBase>(site.call);
      auto *assembly = dyn_cast<InlineAsm>(copy->getCalledOperand());
      if (!assembly || copy->arg_size() != 3 ||
          !copy->getArgOperand(2)->getType()->isIntegerTy(32) ||
          !StringRef(assembly->getAsmString()).contains(", 0x10, $2;")) {
        errs() << "Unsupported actual copy size/payload form\n";
        return 3;
      }
      payload = after.CreateOr(
          after.CreateAnd(payload, after.getInt64(0xffffffff)),
          after.CreateShl(
              after.CreateZExt(copy->getArgOperand(2), after.getInt64Ty()),
              after.getInt64(32)));
    }
    if (site.payload && (site.kind == "shared_store_after" ||
                         site.kind == "shared_load_native_bracket"))
      payload =
          after.CreateOr(after.CreateAnd(payload, after.getInt64(0xffffffff)),
                         after.getInt64(site.storeBytes << 32));
    if (site.deferPublication) {
      auto pending = pendingCheckpoints[site.id];
      Value *count = after.CreateLoad(recordIndexType, ordinal);
      Value *fits = after.CreateICmpULT(count, index(Capacity));
      after.CreateStore(end, pending.tick);
      after.CreateStore(count, pending.index);
      after.CreateStore(fits, pending.valid);
      after.CreateStore(
          after.CreateSelect(fits, after.CreateAdd(count, index(1)), count),
          ordinal);
      after.CreateStore(
          after.CreateOr(after.CreateLoad(after.getInt1Ty(), lost),
                         after.CreateNot(fits)),
          lost);
      continue;
    }
    if (BatchRecords || RecordBatchSize > 1) {
      // Keep a precise boundary before later sites' entry clocks. A batch must
      // never insert its publication inside the next measured interval.
      auto *anchor = after.CreateCall(InlineAsm::get(
          FunctionType::get(after.getVoidTy(), false), "", "", true));
      batches[site.last->getParent()].push_back(
          {site.id, begin, end, payload, anchor});
      continue;
    }
    Value *count = after.CreateLoad(recordIndexType, ordinal);
    Value *selected =
        after.CreateAnd(actor, after.CreateICmpULT(count, index(Capacity)));
    Value *isOverflow =
        after.CreateAnd(actor, after.CreateICmpUGE(count, index(Capacity)));
    Instruction *thenTerm = SplitBlockAndInsertIfThen(selected, next, false);
    IRBuilder<> log(thenTerm);
    Value *offset =
        log.CreateAdd(index(HeaderWords), log.CreateMul(count, index(4)));
    Value *words[] = {log.getInt64(site.id), begin, end, payload};
    if (compactCore)
      publishCore(log, offset, site.id, begin, end);
    else
      for (unsigned i = 0; i < 4; ++i)
        log.CreateStore(words[i], address(log, log.CreateAdd(offset, index(i))))
            ->setAlignment(Align(8));
    log.CreateStore(log.CreateAdd(count, index(1)), ordinal);
    // Saturation is explicit and never overwrites earlier records.
    Instruction *overflowTerm =
        SplitBlockAndInsertIfThen(isOverflow, next, false);
    IRBuilder<> overflow(overflowTerm);
    overflow.CreateStore(overflow.getInt64(1),
                         address(overflow, overflow.getInt64(1)));
  }
  // Reads stay at the native operations. Publish bounded batches at their last
  // exit clock, amortizing control transitions without long-lived full-block
  // state. Loss stops later batches; published counts never include unwritten
  // holes.
  for (auto &blockBatch : batches) {
    unsigned step = BatchRecords ? blockBatch.second.size() : RecordBatchSize;
    for (unsigned start = 0; start < blockBatch.second.size(); start += step) {
      auto batch =
          ArrayRef<Stamp>(blockBatch.second)
              .slice(start, std::min<unsigned>(step, blockBatch.second.size() -
                                                         start));
      Instruction *terminator = batch.back().publicationAnchor;
      IRBuilder<> b(terminator);
      Value *count = b.CreateLoad(recordIndexType, ordinal);
      Value *enabled =
          b.CreateAnd(actor, b.CreateNot(b.CreateLoad(b.getInt1Ty(), lost)));
      Value *fits =
          b.CreateAnd(b.getInt1(batch.size() <= Capacity),
                      b.CreateICmpULE(count, index(Capacity >= batch.size()
                                                       ? Capacity - batch.size()
                                                       : 0)));
      Value *selected = b.CreateAnd(enabled, fits);
      Value *overflowed = b.CreateAnd(enabled, b.CreateNot(fits));
      Instruction *thenTerm =
          SplitBlockAndInsertIfThen(selected, terminator, false);
      IRBuilder<> log(thenTerm);
      unsigned batchIndex = 0;
      auto publish = [&](IRBuilder<> &writer, Value *ordinalValue,
                         const Stamp &stamp) {
        Value *offset = writer.CreateAdd(
            index(HeaderWords), writer.CreateMul(ordinalValue, index(4)));
        Value *words[] = {writer.getInt64(stamp.site), stamp.begin, stamp.end,
                          stamp.payload};
        if (compactCore) {
          publishCore(writer, offset, stamp.site, stamp.begin, stamp.end);
          return;
        }
        if (Actors == 1) {
          Value *packed =
              PoisonValue::get(FixedVectorType::get(writer.getInt64Ty(), 4));
          for (unsigned i = 0; i < 4; ++i)
            packed = writer.CreateInsertElement(packed, words[i], i);
          writer.CreateStore(packed, address(writer, offset))
              ->setAlignment(Align(8));
          return;
        }
        for (unsigned i = 0; i < 4; ++i)
          writer
              .CreateStore(words[i],
                           address(writer, writer.CreateAdd(offset, index(i))))
              ->setAlignment(Align(8));
      };
      for (const Stamp &stamp : batch) {
        publish(log, log.CreateAdd(count, index(batchIndex)), stamp);
        ++batchIndex;
      }
      log.CreateStore(log.CreateAdd(count, index(batchIndex)), ordinal);
      Instruction *overflowTerm =
          SplitBlockAndInsertIfThen(overflowed, terminator, false);
      IRBuilder<> overflow(overflowTerm);
      // Preserve the old saturated-prefix behavior when only part of a batch
      // fits. No hole or earlier record is overwritten, including capacity=1.
      for (unsigned i = 0; i < batch.size(); ++i) {
        overflow.SetInsertPoint(overflowTerm);
        Value *slot = overflow.CreateAdd(count, index(i));
        Value *fitsOne = overflow.CreateICmpULT(slot, index(Capacity));
        auto *partialTerm =
            SplitBlockAndInsertIfThen(fitsOne, overflowTerm, false);
        IRBuilder<> partial(partialTerm);
        publish(partial, slot, batch[i]);
      }
      overflow.SetInsertPoint(overflowTerm);
      overflow.CreateStore(index(Capacity), ordinal);
      overflow.CreateStore(overflow.getTrue(), lost);
      overflow.CreateStore(overflow.getInt64(1),
                           address(overflow, overflow.getInt64(1)));
    }
    for (const Stamp &stamp : blockBatch.second)
      stamp.publicationAnchor->eraseFromParent();
  }
  SmallVector<ReturnInst *> returns;
  for (auto &block : function)
    if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator()))
      returns.push_back(ret);
  for (auto *ret : returns) {
    for (const auto &entry : pendingCheckpoints) {
      IRBuilder<> condition(ret);
      Value *enabled =
          condition.CreateAnd(actor, condition.CreateLoad(condition.getInt1Ty(),
                                                          entry.second.valid));
      auto *publishTerm = SplitBlockAndInsertIfThen(enabled, ret, false);
      IRBuilder<> publish(publishTerm);
      Value *tick = publish.CreateLoad(publish.getInt64Ty(), entry.second.tick);
      Value *savedIndex =
          publish.CreateLoad(recordIndexType, entry.second.index);
      Value *offset = publish.CreateAdd(
          index(HeaderWords), publish.CreateMul(savedIndex, index(4)));
      Value *words[] = {publish.getInt64(entry.first), tick, tick,
                        publish.getInt64(0)};
      if (Actors == 1) {
        Value *packed =
            PoisonValue::get(FixedVectorType::get(publish.getInt64Ty(), 4));
        for (unsigned i = 0; i < 4; ++i)
          packed = publish.CreateInsertElement(packed, words[i], i);
        publish.CreateStore(packed, address(publish, offset))
            ->setAlignment(Align(8));
      } else {
        for (unsigned i = 0; i < 4; ++i)
          publish
              .CreateStore(words[i], address(publish, publish.CreateAdd(
                                                          offset, index(i))))
              ->setAlignment(Align(8));
      }
    }
    auto *term = SplitBlockAndInsertIfThen(actor, ret, false);
    IRBuilder<> b(term);
    b.CreateStore(b.CreateZExtOrTrunc(b.CreateLoad(recordIndexType, ordinal),
                                      b.getInt64Ty()),
                  address(b, b.getInt64(0)));
    if (!commonPlan && DetailLevel == 1)
      b.CreateStore(
          b.CreateZExt(b.CreateLoad(b.getInt1Ty(), lost), b.getInt64Ty()),
          address(b, b.getInt64(1)));
    const uint64_t magic = compactCore        ? 0x46504c37
                           : DetailLevel == 1 ? 0x46504c35
                                              : 0x46504c34;
#if !defined(FLAGPRISM_TIANSHU_RECORDER) &&                                    \
    !defined(FLAGPRISM_MTHREADS_RECORDER)
    b.CreateStore(b.getInt64(magic), address(b, b.getInt64(2)));
#endif
    Value *headerProgram = program;
    if (deferredProgramIdentity) {
#if defined(FLAGPRISM_TIANSHU_RECORDER) || defined(FLAGPRISM_MTHREADS_RECORDER)
      Value *headerNX = b.CreateZExt(
          reg(b, *module, "llvm.nvvm.read.ptx.sreg.nctaid.x"), b.getInt64Ty());
      Value *headerNY = b.CreateZExt(
          reg(b, *module, "llvm.nvvm.read.ptx.sreg.nctaid.y"), b.getInt64Ty());
#else
      // Dispatch extents are uint32. Widen before ceil division so a
      // legal non-multiple extent near UINT32_MAX cannot wrap on addition.
      Value *packet = b.CreateCall(module->getOrInsertFunction(
          DispatchIntrinsic,
          FunctionType::get(PointerType::get(context, 4), false)));
      auto headerGridExtent = [&](unsigned dim, Value *blockExtent) {
        Value *at =
            b.CreateGEP(b.getInt8Ty(), packet, b.getInt64(12 + dim * 4));
        Value *extent =
            b.CreateZExt(b.CreateLoad(b.getInt32Ty(), at), b.getInt64Ty());
        Value *block = b.CreateZExt(blockExtent, b.getInt64Ty());
        return b.CreateUDiv(
            b.CreateAdd(extent, b.CreateSub(block, b.getInt64(1))), block);
      };
      Value *headerNX = headerGridExtent(0, ntx);
      Value *headerNY = headerGridExtent(1, nty);
#endif
      headerProgram = b.CreateAdd(
          b.CreateZExt(x, b.getInt64Ty()),
          b.CreateMul(
              b.CreateZExt(headerNX, b.getInt64Ty()),
              b.CreateAdd(b.CreateZExt(y, b.getInt64Ty()),
                          b.CreateMul(b.CreateZExt(headerNY, b.getInt64Ty()),
                                      b.CreateZExt(z, b.getInt64Ty())))));
    }
    b.CreateStore(b.CreateZExt(headerProgram, b.getInt64Ty()),
                  address(b, b.getInt64(3)));
    b.CreateStore(sharedBase, address(b, b.getInt64(4)));
    b.CreateStore(publishedActorIndex, address(b, b.getInt64(5)));
#if defined(FLAGPRISM_MTHREADS_RECORDER)
    // A single observer writes this slot. MUSA reads the trace only after
    // kernel retirement and a same-stream device-to-host copy, which also
    // makes the payload visible. Do not mark the whole kernel as atomic.
    // The untouched upper half of this word stays zero from initialization.
    b.CreateStore(b.getInt32(magic), address(b, b.getInt64(2)))
        ->setAlignment(Align(8));
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
    // Each observer has a disjoint fixed slot extent. Publish its completed
    // header atomically after all payload and overflow writes.
    // The upper half of the marker stays zero from stream initialization.
    // CoreX lowers the 32-bit native exchange, while i64 exchange requires
    // an unsupported runtime library operation on BI-V150.
    b.CreateAtomicRMW(AtomicRMWInst::Xchg, address(b, b.getInt64(2)),
                      b.getInt32(magic), Align(8), AtomicOrdering::Release);
#endif
  }
  if (unobserved) {
    auto sourceArg = unobserved->arg_begin();
    for (Argument &argument : function.args())
      (sourceArg++)->replaceAllUsesWith(&argument);
    BasicBlock *plainEntry = &unobserved->getEntryBlock();
    function.splice(function.end(), unobserved);
    unobserved->eraseFromParent();
    BasicBlock *dispatch = programBoundary->getParent();
    BasicBlock *observed =
        dispatch->splitBasicBlock(programBoundary, "flagprism.observed");
    dispatch->getTerminator()->eraseFromParent();
    auto *dispatchBranch =
        BranchInst::Create(observed, plainEntry, programSelected, dispatch);
#ifdef FLAGPRISM_AMD_RECORDER
    if (separateSelection)
      dispatchBranch->setMetadata(
          LLVMContext::MD_prof,
          MDBuilder(context).createBranchWeights(1, 10000));
#endif
    programBoundary->eraseFromParent();
  }
  DominatorTree dominators(function);
  SmallVector<AllocaInst *> allocas{ordinal, lost};
  allocas.append(deferredAllocas);
  PromoteMemToReg(allocas, dominators);
  for (auto &[instruction, location] : nativeOrigins)
    instruction->setDebugLoc(location);
  if (verifyModule(*module, &errs()))
    return 4;
  std::error_code error;
  raw_fd_ostream output(Output, error);
  if (error) {
    errs() << error.message();
    return 5;
  }
  std::string nativeText;
  raw_string_ostream nativeStream(nativeText);
  module->print(nativeStream, nullptr);
  size_t restore = 0;
#if defined(FLAGPRISM_MTHREADS_RECORDER)
  constexpr StringLiteral normalKernel = "define ptx_kernel ";
  constexpr StringLiteral nativeKernel = "define mtgpu_kernel ";
  while ((restore = nativeText.find(normalKernel.str(), restore)) !=
         std::string::npos) {
    nativeText.replace(restore, normalKernel.size(), nativeKernel.str());
    restore += nativeKernel.size();
  }
#elif defined(FLAGPRISM_TIANSHU_RECORDER)
  constexpr StringLiteral normalKernel = "define ptx_kernel ";
  constexpr StringLiteral nativeKernel = "define iluvatar_kernel ";
  while ((restore = nativeText.find(normalKernel.str(), restore)) !=
         std::string::npos) {
    nativeText.replace(restore, normalKernel.size(), nativeKernel.str());
    restore += nativeKernel.size();
  }
#elif !defined(FLAGPRISM_HCU_RECORDER) && !defined(FLAGPRISM_AMD_RECORDER)
  while ((restore = nativeText.find("ptx_kernel", restore)) != std::string::npos) {
      nativeText.replace(restore, 10, "metaxgpu_kernel");
      restore += 15;
  }
#endif
  size_t attr = 0;
  while ((attr = nativeText.find("captures(none)", attr)) !=
         std::string::npos) {
    nativeText.replace(attr, 14, "nocapture");
    attr += 9;
  }
#ifdef FLAGPRISM_AMD_RECORDER
  // LLVM 22 can add this attribute when it materializes intrinsic declarations.
  // The packaged ROCm compiler cannot parse it. Dropping the assertion leaves
  // the intrinsic and its execution semantics intact.
  constexpr StringLiteral optionalAttribute = " nocreateundeforpoison ";
  for (size_t start = nativeText.find("\nattributes #");
       start != std::string::npos;
       start = nativeText.find("\nattributes #", start + 1)) {
    auto position = nativeText.find(optionalAttribute.str(), start);
    if (position < nativeText.find('\n', start + 1))
      nativeText.replace(position, optionalAttribute.size(), " ");
  }
#endif
  output << nativeText;
  output.close();
  if (output.has_error()) {
    errs() << "Failed writing complete LLVM output\n";
    return 5;
  }
  raw_fd_ostream manifest(Manifest, error);
  if (error) {
    errs() << error.message();
    return 5;
  }
  json::Object manifestObject{
      {"schema_version", 1},
      {"observation_inventory",
       commonPlan ? retainedJSON(commonInventoryText) : json::Value(nullptr)},
      {"event_plan",
       commonPlan ? retainedJSON(commonPlanText) : json::Value(nullptr)},
      {"detail_level", DetailLevel.getValue()},
      {"phase_policy",
       commonPlan ? "public-event-plan-v1"
       : DetailLevel == 1
           ? "cfg-source-or-native-role-after-checkpoint-coordinates-v5"
           : "legacy-logical-sites-v1"},
      {"source_execution_inventory", std::move(sourceInventory)},
      {"record_layout_version", compactCore ? 2 : 1},
      {"header_identity_version", DetailLevel == 1 ? 2 : 1},
      {"shared_base_status", collectSharedBase ? "recorded" : "not_requested"},
      {"header_encoding",
       DetailLevel == 1 ? "metax-program-coordinates-v2" : "linear-program-v1"},
      {"program_identity_encoding",
       DetailLevel == 1 ? "coordinates-x32-y32-z32" : "linear-program-u64"},
      {"prototype_only", false},
      {"recorder_backend", RecorderBackend},
      {"batch_records", BatchRecords || RecordBatchSize > 1},
      {"record_batch_size", BatchRecords ? 0u : RecordBatchSize.getValue()},
      {"publication_policy",
       DetailLevel == 1 ? "bounded-eight-register-tail-and-streaming-batches-v5"
                        : "bounded-site-batches-v3"},
      {"deferred_checkpoint_limit", DetailLevel == 1 ? 8 : 0},
      {"bypass_unselected_programs",
       CompactPrograms && BypassUnselectedPrograms},
      {"program_identity_computation",
       deferredProgramIdentity ? "selected_observer_header" : "entry"},
      {"scratch_arg", scratchIndex},
      {"profile_argument_abi", ProfileABI.getValue()},
      {"block_dimensions", json::Array{block[0], block[1], block[2]}},
      {"max_sites", LogicalBudget.getValue()},
      {"unselected_sites", std::move(unselected)},
      {"capacity_per_program", Capacity},
      {"capacity_policy",
       AutoCapacity ? "bounded-actor-bytes-v4" : "explicit-record-count"},
      {"automatic_pair_budget_bytes", AutoCapacity ? CaptureBudgetBytes : 0},
      {"requires_full_footprint", requiresFullFootprint},
      {"header_words", HeaderWords},
      {"actors", Actors},
      {"observer_selection", "one_actual_thread_per_program"},
      {"dependency_footprint_complete", Actors == blockActors},
      {"group_matrix", GroupMatrix.getValue()},
      {"compute_operand_fence_version", DetailLevel == 1 ? 0 : 1},
      {"native_origin_marker_version", 1},
      {"compact_programs", CompactPrograms.getValue()},
      {"word_layout", "program/logical_word/actor"},
      {"segment_words", SegmentWords},
      {"observer", "actual flattened CTA thread per program"},
      {"sites", std::move(inventory)},
      {"source_cost_qualified", false},
      {"epoch_qualified", false}};
  if (commonPlan)
    manifestObject.erase("detail_level");
  if (compactCore)
    manifestObject["record_encoding"] = "metax-core16-delta32-escape-v1";
  manifest << formatv("{0:2}\n", json::Value(std::move(manifestObject)));
  manifest.close();
  if (manifest.has_error()) {
    errs() << "Failed writing complete manifest\n";
    return 5;
  }
  return 0;
}
