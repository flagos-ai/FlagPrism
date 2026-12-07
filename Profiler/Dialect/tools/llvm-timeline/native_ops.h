#pragma once

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"

namespace {
using namespace llvm;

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

static std::string nativeRole(StringRef kind) {
  if (kind.ends_with("_memory_copy_issue_bracket"))
    return "memory_copy";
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

} // namespace
