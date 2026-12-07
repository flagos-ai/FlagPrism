// Isolated late-recording experiment. Not a default backend or qualified ABI.
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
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
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include <system_error>
using namespace llvm;
static cl::opt<std::string> Input(cl::Positional, cl::Required);
static cl::opt<std::string> Output("output", cl::Required);
static cl::opt<std::string> Manifest("manifest", cl::Required);
static cl::opt<int> ScratchArg("scratch-arg", cl::init(-1));
static cl::opt<unsigned> ProfileABI("flagtree-profile-abi", cl::init(0));
static cl::opt<unsigned> LogicalBudget("max-sites", cl::init(8));
static cl::opt<bool> BatchRecords("batch-records", cl::init(false));
static cl::opt<unsigned> RecordCapacity("capacity", cl::init(512));
static cl::opt<bool> AutoCapacity("auto-capacity", cl::init(false));
static cl::opt<unsigned> ObserverActors("actors", cl::init(0));
static cl::opt<bool> FullCTA("full-cta", cl::init(false),
                             cl::desc("Record every thread in the target CTA"));
static cl::opt<bool> GroupMatrix("group-matrix", cl::init(false));
static cl::opt<bool> CompactPrograms("compact-programs", cl::init(false));
static cl::opt<bool> InventoryOnly("inventory-only", cl::init(false));
static cl::opt<std::string> EventPlanPath("event-plan", cl::init(""));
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
  std::string commonEvent{};
};
struct Stamp {
  unsigned site;
  Value *begin;
  Value *end;
  Value *payload;
};
static std::string classify(Instruction &instruction);
static bool measuresWait(const Site &site) {
  return site.interval && (StringRef(site.kind).ends_with("wait_bracket") ||
                           site.kind == "cta_barrier_after");
}
// Record the launch predicate independently of optional address payload. A
// predicated-off instruction has timestamp readers but did not issue.
static Value *issuePredicate(const Site &site) {
  if (site.kind != "tma_copy_issue_bracket" &&
      site.kind != "mbarrier_signal_issue_bracket")
    return nullptr;
  auto *call = dyn_cast<CallBase>(site.call);
  auto *assembly =
      call ? dyn_cast<InlineAsm>(call->getCalledOperand()) : nullptr;
  if (!assembly ||
      !StringRef(assembly->getAsmString()).trim().starts_with("@$0 ") ||
      call->arg_empty() || !call->getArgOperand(0)->getType()->isIntegerTy(1))
    return nullptr;
  return call->getArgOperand(0);
}
#include "common-observation.h"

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
static std::string classify(Instruction &instruction) {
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
    if (name == "llvm.nvvm.cp.async.commit.group")
      return "commit_after";
    if (name == "llvm.nvvm.cp.async.wait.group")
      return "wait_bracket";
    if (name.starts_with("llvm.nvvm.cp.async.bulk.wait.group"))
      return "bulk_wait_bracket";
    if (name == "llvm.nvvm.cp.async.bulk.commit.group")
      return "bulk_commit_issue_bracket";
    if (name.starts_with("llvm.nvvm.cp.async.bulk."))
      return "tma_copy_issue_bracket";
    if (name.starts_with("llvm.nvvm.mbarrier.")) {
      StringRef op = name.drop_front(StringRef("llvm.nvvm.mbarrier.").size());
      if (op == "init" || op.starts_with("init.") || op == "arrive" ||
          op.starts_with("arrive.") || op == "inval" ||
          op.starts_with("inval.") || op == "expect.tx" ||
          op.starts_with("expect.tx."))
        return "mbarrier_signal_issue_bracket";
    }
    if (name.starts_with("llvm.nvvm.wgmma.wait.group.") ||
        name.starts_with("llvm.nvvm.tcgen05.wait."))
      return "tensor_wait_bracket";
    if (name.starts_with("llvm.nvvm.wgmma.mma.async.") ||
        name.starts_with("llvm.nvvm.tcgen05.mma."))
      return "async_matrix_issue_bracket";
    if (name.starts_with("llvm.nvvm.tcgen05.ld.") ||
        name.starts_with("llvm.nvvm.tcgen05.st.") ||
        name.starts_with("llvm.nvvm.tcgen05.commit.") ||
        name.starts_with("llvm.nvvm.wgmma.commit.group."))
      return "tensor_transfer_issue_bracket";
    if (name == "llvm.nvvm.barrier.cta.sync.aligned.all")
      return "cta_barrier_after";
    if (name == "llvm.nvvm.barrier.cta.sync.all" ||
        name == "llvm.nvvm.barrier.cta.sync.aligned.count" ||
        name == "llvm.nvvm.barrier.cta.sync.count")
      return "cta_wait_bracket";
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
    if (text == "cp.async.cg.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;" ||
        text == "cp.async.ca.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;")
      return "copy_submit_after";
    if (text.trim() ==
        "{\n\t.reg .pred complete;\n\twaitLoop:\n\t"
        "mbarrier.try_wait.parity.shared.b64 complete, [$0], $1;\n\t"
        "@!complete bra.uni waitLoop;\n}")
      return "mbarrier_wait_bracket";
    if (text.count(';') == 1) {
      StringRef op = text.trim();
      if (op.starts_with("@$0 "))
        op = op.drop_front(4);
      if (op.starts_with("cp.async.bulk.wait_group."))
        return "bulk_wait_bracket";
      if (op.starts_with("cp.async.bulk.commit_group"))
        return "bulk_commit_issue_bracket";
      if (op.starts_with("cp.async.bulk."))
        return "tma_copy_issue_bracket";
      if (op.starts_with("mbarrier.init.") ||
          op.starts_with("mbarrier.arrive.") ||
          op.starts_with("mbarrier.expect_tx.") ||
          op.starts_with("mbarrier.inval."))
        return "mbarrier_signal_issue_bracket";
      if (op.starts_with("mma.sync."))
        return "matrix_issue_bracket";
      if (op.starts_with("wgmma.mma_async.") || op.starts_with("tcgen05.mma."))
        return "async_matrix_issue_bracket";
      if (op.starts_with("wgmma.wait_group.") ||
          op.starts_with("tcgen05.wait::"))
        return "tensor_wait_bracket";
      if (op.starts_with("tcgen05.ld.") || op.starts_with("tcgen05.st.") ||
          op.starts_with("tcgen05.commit.") ||
          op.starts_with("wgmma.commit_group"))
        return "tensor_transfer_issue_bracket";
    }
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
static Value *reg(IRBuilder<> &b, Module &m, StringRef name) {
  return b.CreateCall(
      m.getOrInsertFunction(name, FunctionType::get(b.getInt32Ty(), false)));
}
// Preserve scalar bits across an opaque tied-register compiler dependency.
// This is not a hardware barrier or a final-machine ordering certificate.
static Value *computeInputFence(IRBuilder<> &b, Value *value, Value *begin) {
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
  unsigned width = bits <= 16 ? 16 : bits <= 32 ? 32 : 64;
  auto *integer = b.getIntNTy(width);
  Value *input =
      type->isIntegerTy() ? value : b.CreateBitCast(value, b.getIntNTy(bits));
  input = b.CreateZExtOrTrunc(input, integer);
  std::string constraint = width == 16 ? "h" : width == 32 ? "r" : "l";
  auto *signature =
      FunctionType::get(integer, {integer, b.getInt64Ty()}, false);
  auto *assembly =
      InlineAsm::get(signature, "// flagprism_compute_input_dependency $2",
                     "=" + constraint + ",0,l,~{memory}", true);
  Value *result = b.CreateCall(signature, assembly, {input, begin});
  result = b.CreateZExtOrTrunc(result, b.getIntNTy(bits));
  return type->isIntegerTy() ? result : b.CreateBitCast(result, type);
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
                    ArrayRef<Value *> dependencies = {},
                    Value *enabled = nullptr) {
  std::string text = "// flagprism_late_probe_site_" + std::to_string(site) +
                     "_" + phase.str() + "\n";
  SmallVector<Type *> types;
  std::string constraints = "=l";
  for (Value *dependency : dependencies) {
    unsigned bits = dependency->getType()->getIntegerBitWidth();
    types.push_back(dependency->getType());
    constraints += bits == 16 ? ",h" : bits == 32 ? ",r" : ",l";
    text += "// flagprism_compute_output_dependency $" +
            std::to_string(types.size()) + "\n";
  }
  SmallVector<Value *> arguments(dependencies.begin(), dependencies.end());
  if (enabled) {
    // Preserve collective execution: predicate only the observation, never the
    // original work. Unselected lanes do not read the costly global timer.
    types.push_back(enabled->getType());
    arguments.push_back(enabled);
    constraints += ",b";
    text += "\tmov.u64 $0, 0;\n\t@$" + std::to_string(types.size()) +
            " mov.u64 $0, %globaltimer;";
  } else {
    text += "\tmov.u64 $0, %globaltimer;";
  }
  constraints += ",~{memory}";
  auto *signature = FunctionType::get(b.getInt64Ty(), types, false);
  return b.CreateCall(InlineAsm::get(signature, text, constraints, true),
                      arguments);
}
int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv);
  LLVMContext context;
  SMDiagnostic diagnostic;
  auto input = MemoryBuffer::getFile(Input);
  if (!input) {
    errs() << "Cannot read ordinary LLVM input\n";
    return 1;
  }
  auto module = parseIR((*input)->getMemBufferRef(), diagnostic, context);
  if (!module) {
    diagnostic.print(argv[0], errs());
    return 1;
  }
  SmallVector<Function *> kernels;
  for (auto &function : *module)
    if (!function.isDeclaration() &&
        function.getCallingConv() == CallingConv::PTX_Kernel)
      kernels.push_back(&function);
  if (kernels.size() != 1) {
    errs() << "Expected one ordinary PTX kernel\n";
    return 2;
  }
  Function &function = *kernels.front();
  if (RecordCapacity < 1 || RecordCapacity > 4096 || LogicalBudget < 1 ||
      LogicalBudget > 128) {
    errs() << "Invalid bounded capture capacity/selection\n";
    return 2;
  }
  StringRef blockText =
      function.getFnAttribute("nvvm.reqntid").getValueAsString();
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
  const bool commonPlan = !EventPlanPath.empty();
  std::string commonPlanText;
  json::Value commonPlanValue(nullptr);
  bool collectPayload = true;
  if (commonPlan) {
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
    commonPlanValue = std::move(*parsed);
    auto *plan = commonPlanValue.getAsObject();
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
    collectPayload = llvm::any_of(*requested, [](const json::Value &field) {
      return field.getAsString() == "available_payload";
    });
  }
  bool requiresFullFootprint = false;
  bool hasAsyncBulkPipeline = false;
  for (auto &basicBlock : function)
    for (auto &instruction : basicBlock) {
      std::string kind = classify(instruction);
      requiresFullFootprint |= kind == "copy_submit_after" ||
                               kind == "matrix_issue_bracket" ||
                               kind == "async_matrix_issue_bracket" ||
                               kind == "tma_copy_issue_bracket";
      hasAsyncBulkPipeline |=
          kind == "tma_copy_issue_bracket" || kind == "mbarrier_wait_bracket";
    }
  // Full-CTA auxiliary observations reconstruct address/dependency footprints.
  // Bulk pipelines can run their copy and compute on different warps, so a
  // first-four-thread sample cannot represent their timing-only profile.
  if (FullCTA && ObserverActors.getNumOccurrences()) {
    errs() << "Cannot combine --full-cta with --actors\n";
    return 2;
  }
  const bool fullCTA = FullCTA || hasAsyncBulkPipeline ||
                       (requiresFullFootprint && collectPayload);
  const uint64_t Actors = ObserverActors ? ObserverActors.getValue()
                          : fullCTA      ? blockActors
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
                 kind == "warp_sync_issue_bracket")
        payload = cast<CallBase>(call)->getArgOperand(0);
      bool interval = kind != "commit_after";
      if (!sites.empty() &&
          ((GroupMatrix && kind == "matrix_issue_bracket") ||
           (kind == "compute_issue_bracket" &&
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
    if (!EventPlanPath.empty()) {
      errs() << "Inventory mode cannot consume a plan\n";
      return 2;
    }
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
  std::string commonInventoryText;
  if (commonPlan) {
    auto inventoryObject =
        observationInventory(function, sites, (*input)->getBuffer());
    raw_string_ostream inventoryStream(commonInventoryText);
    inventoryStream << formatv("{0}", json::Value(std::move(inventoryObject)));
    inventoryStream.flush();
    auto *plan = commonPlanValue.getAsObject();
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
        std::string role = nativeRole(*member);
        roles.push_back(role);
        if (member->call->getParent() != first.call->getParent() ||
            (!sourcePhase && role != nativeRole(first)) ||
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
              nativeRole(site) != "bookkeeping") {
            errs() << "Source phase skips intervening native work\n";
            return 2;
          }
      }
      std::string semantics = measuresWait(first) ? "wait_bracket"
                              : first.interval    ? "issue"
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
          event->getString("role") != (sourcePhase
                                           ? StringRef("source_phase")
                                           : StringRef(nativeRole(first))) ||
          event->getString("end_anchor") != endAnchor(last)) {
        errs() << "Public anchors or semantics differ from inventory\n";
        return 2;
      }
      if (fields->size() > 1 || (!collectPayload && !fields->empty()) ||
          (!fields->empty() && (!first.payload || group.size() != 1))) {
        errs() << "Unsupported public payload selection\n";
        return 2;
      }
      if (!fields->empty()) {
        const auto *field = fields->front().getAsObject();
        if (!field || field->getString("name") != "native_payload" ||
            field->getString("type") != "u64" ||
            field->getString("native_binding") !=
                "existing_nvidia_payload_v1") {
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
      // A single payload-bearing native event keeps its original producer
      // members (e.g. actual MMA instructions), not intervening bookkeeping.
      // Aggregate timing spans retain all definitions for dependency fencing.
      if (!(collectPayload && group.size() == 1 && !sourcePhase)) {
        site.origins.clear();
        for (Instruction *member = first.call;;
             member = member->getNextNode()) {
          site.origins.push_back(member);
          if (member == last.last)
            break;
          if (!member->getNextNode()) {
            errs() << "Unreachable public endpoint\n";
            return 2;
          }
        }
        site.members = site.origins.size();
      }
      raw_string_ostream eventStream(site.commonEvent);
      eventStream << formatv("{0}", value);
      eventStream.flush();
      planned.push_back(std::move(site));
    }
    sites = std::move(planned);
  }

  scratch->removeAttr(Attribute::ReadNone);
  scratch->removeAttr(Attribute::ReadOnly);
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
    if (commonPlan || !optional(site) || chosen.contains(sourceKey(site)))
      selected.push_back(site);
    else
      unselected.push_back(json::Object{{"site_id", site.id},
                                        {"kind", site.kind},
                                        {"reason", "logical_site_budget"}});
  }
  sites = std::move(selected);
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
    if (issuePredicate(site))
      row["issue_predicate_in_payload"] = true;
    if (auto location = instruction.getDebugLoc()) {
      row["line"] = location.getLine();
      row["column"] = location.getCol();
      row["file"] = location->getFilename();
      row["directory"] = location->getDirectory();
    }
    if (commonPlan) {
      row["common_event"] = retainedJSON(site.commonEvent);
      row["payload_collection"] = site.payload     ? "recorded"
                                  : collectPayload ? "unavailable_for_event"
                                                   : "not_requested";
    }
    row["member_count"] = site.members;
    json::Array members;
    for (Instruction *member : site.origins) {
      json::Object origin;
      if (auto location = member->getDebugLoc()) {
        origin["line"] = location.getLine();
        origin["column"] = location.getCol();
        origin["file"] = location->getFilename();
        origin["directory"] = location->getDirectory();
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
  Instruction *entry = &*function.getEntryBlock().getFirstInsertionPt();
  IRBuilder<> init(entry);
  auto *lost =
      init.CreateAlloca(init.getInt1Ty(), nullptr, "flagprism.late.lost");
  init.CreateStore(init.getFalse(), lost);
  auto *ordinal =
      init.CreateAlloca(init.getInt64Ty(), nullptr, "flagprism.late.ordinal");
  init.CreateStore(init.getInt64(0), ordinal);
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
  Value *x = reg(init, *module, "llvm.nvvm.read.ptx.sreg.ctaid.x"),
        *y = reg(init, *module, "llvm.nvvm.read.ptx.sreg.ctaid.y"),
        *z = reg(init, *module, "llvm.nvvm.read.ptx.sreg.ctaid.z");
  Value *nx = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.x"),
        *ny = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.y");
  Value *program = init.CreateAdd(
      init.CreateZExt(x, init.getInt64Ty()),
      init.CreateMul(
          init.CreateZExt(nx, init.getInt64Ty()),
          init.CreateAdd(
              init.CreateZExt(y, init.getInt64Ty()),
              init.CreateMul(init.CreateZExt(ny, init.getInt64Ty()),
                             init.CreateZExt(z, init.getInt64Ty())))));
  auto *sharedSymbol = module->getNamedGlobal("global_smem");
  if ((!sharedSymbol || sharedSymbol->getAddressSpace() != 3) &&
      llvm::any_of(sites, [](const Site &site) {
        return StringRef(site.kind).starts_with("shared_") ||
               site.kind == "copy_submit_after";
      })) {
    errs() << "Missing actual compiler dynamic-shared symbol\n";
    return 2;
  }
  Value *sharedBase = sharedSymbol
                          ? init.CreatePtrToInt(sharedSymbol, init.getInt64Ty())
                          : init.getInt64(0);
  Value *physicalProgram = init.CreateZExt(program, init.getInt64Ty());
  Value *programSelected = init.getTrue();
  if (CompactPrograms) {
    Value *nz = reg(init, *module, "llvm.nvvm.read.ptx.sreg.nctaid.z");
    Value *total =
        init.CreateMul(init.CreateZExt(nx, init.getInt64Ty()),
                       init.CreateMul(init.CreateZExt(ny, init.getInt64Ty()),
                                      init.CreateZExt(nz, init.getInt64Ty())));
    programSelected = init.CreateOr(
        init.CreateICmpEQ(physicalProgram, init.getInt64(0)),
        init.CreateICmpEQ(physicalProgram,
                          init.CreateSub(total, init.getInt64(1))));
    physicalProgram =
        init.CreateSelect(init.CreateICmpEQ(physicalProgram, init.getInt64(0)),
                          init.getInt64(0), init.getInt64(1));
    actor = init.CreateAnd(actor, programSelected);
  }
  Value *base = init.CreateMul(physicalProgram, init.getInt64(SegmentWords));
  auto address = [&](IRBuilder<> &b, Value *offset) {
    return b.CreateGEP(
        b.getInt64Ty(), scratch,
        b.CreateAdd(base, b.CreateAdd(b.CreateMul(offset, b.getInt64(Actors)),
                                      actorIndex)));
  };
  MapVector<BasicBlock *, SmallVector<Stamp>> batches;
  for (Site &site : sites) {
    IRBuilder<> before(site.call);
    Value *begin = site.interval
                       ? clock(before, site.id, "entry", {},
                               commonPlan && !collectPayload ? actor : nullptr)
                       : nullptr;
    SmallPtrSet<Instruction *, 32> computeMembers;
    if (site.interval && (site.kind == "compute_issue_bracket" ||
                          site.kind == "source_phase_issue_bracket")) {
      for (Instruction *member : site.origins)
        computeMembers.insert(member);
      for (Instruction *member : site.origins) {
        unsigned limit = isa<CallBase>(member)
                             ? cast<CallBase>(member)->arg_size()
                             : member->getNumOperands();
        for (unsigned i = 0; i < limit; ++i) {
          Value *input = member->getOperand(i);
          if (isa<Constant>(input) ||
              computeMembers.contains(dyn_cast<Instruction>(input)))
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
    for (Instruction *member : site.origins) {
      if (computeMembers.contains(member) &&
          llvm::any_of(member->users(), [&](User *user) {
            return !computeMembers.contains(dyn_cast<Instruction>(user));
          }))
        appendComputeOutputs(after, member, computeOutputs);
    }
    Value *end = clock(after, site.id, "exit", computeOutputs,
                       commonPlan && !collectPayload ? actor : nullptr);
    if (!begin)
      begin = end;
    Value *payload = after.getInt64(0);
    if (Value *predicate = issuePredicate(site)) {
      payload = after.CreateZExt(predicate, after.getInt64Ty());
    } else if (site.payload) {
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
    if (BatchRecords) {
      batches[site.call->getParent()].push_back({site.id, begin, end, payload});
      continue;
    }
    Value *count = after.CreateLoad(after.getInt64Ty(), ordinal);
    Value *selected = after.CreateAnd(
        actor, after.CreateICmpULT(count, after.getInt64(Capacity)));
    Value *isOverflow = after.CreateAnd(
        actor, after.CreateICmpUGE(count, after.getInt64(Capacity)));
    Instruction *thenTerm = SplitBlockAndInsertIfThen(selected, next, false);
    IRBuilder<> log(thenTerm);
    Value *offset = log.CreateAdd(log.getInt64(HeaderWords),
                                  log.CreateMul(count, log.getInt64(4)));
    Value *words[] = {log.getInt64(site.id), begin, end, payload};
    for (unsigned i = 0; i < 4; ++i)
      log.CreateStore(words[i],
                      address(log, log.CreateAdd(offset, log.getInt64(i))))
          ->setAlignment(Align(8));
    log.CreateStore(log.CreateAdd(count, log.getInt64(1)), ordinal);
    // Saturation is explicit and never overwrites earlier records.
    Instruction *overflowTerm =
        SplitBlockAndInsertIfThen(isOverflow, next, false);
    IRBuilder<> overflow(overflowTerm);
    overflow.CreateStore(overflow.getInt64(1),
                         address(overflow, overflow.getInt64(1)));
  }
  // Reads stay at the native operations. Publishing at the original block end
  // avoids a control transition and global stores between every pair of ops.
  // Loss stops later batches; published counts never include unwritten holes.
  for (auto &batch : batches) {
    Instruction *terminator = batch.first->getTerminator();
    IRBuilder<> b(terminator);
    Value *count = b.CreateLoad(b.getInt64Ty(), ordinal);
    Value *enabled =
        b.CreateAnd(actor, b.CreateNot(b.CreateLoad(b.getInt1Ty(), lost)));
    Value *fits = b.CreateAnd(
        b.getInt1(batch.second.size() <= Capacity),
        b.CreateICmpULE(count, b.getInt64(Capacity >= batch.second.size()
                                              ? Capacity - batch.second.size()
                                              : 0)));
    Value *selected = b.CreateAnd(enabled, fits);
    Value *overflowed = b.CreateAnd(enabled, b.CreateNot(fits));
    Instruction *thenTerm =
        SplitBlockAndInsertIfThen(selected, terminator, false);
    IRBuilder<> log(thenTerm);
    unsigned index = 0;
    for (const Stamp &stamp : batch.second) {
      Value *offset =
          log.CreateAdd(log.getInt64(HeaderWords),
                        log.CreateMul(log.CreateAdd(count, log.getInt64(index)),
                                      log.getInt64(4)));
      Value *words[] = {log.getInt64(stamp.site), stamp.begin, stamp.end,
                        stamp.payload};
      for (unsigned i = 0; i < 4; ++i)
        log.CreateStore(words[i],
                        address(log, log.CreateAdd(offset, log.getInt64(i))))
            ->setAlignment(Align(8));
      ++index;
    }
    log.CreateStore(log.CreateAdd(count, log.getInt64(index)), ordinal);
    Instruction *overflowTerm =
        SplitBlockAndInsertIfThen(overflowed, terminator, false);
    IRBuilder<> overflow(overflowTerm);
    overflow.CreateStore(overflow.getTrue(), lost);
    overflow.CreateStore(overflow.getInt64(1),
                         address(overflow, overflow.getInt64(1)));
  }
  SmallVector<ReturnInst *> returns;
  for (auto &block : function)
    if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator()))
      returns.push_back(ret);
  for (auto *ret : returns) {
    auto *term = SplitBlockAndInsertIfThen(actor, ret, false);
    IRBuilder<> b(term);
    b.CreateStore(b.CreateLoad(b.getInt64Ty(), ordinal),
                  address(b, b.getInt64(0)));
    b.CreateStore(b.getInt64(0x46504c34), address(b, b.getInt64(2)));
    b.CreateStore(b.CreateZExt(program, b.getInt64Ty()),
                  address(b, b.getInt64(3)));
    b.CreateStore(sharedBase, address(b, b.getInt64(4)));
    b.CreateStore(actorIndex, address(b, b.getInt64(5)));
  }
  DominatorTree dominators(function);
  SmallVector<AllocaInst *> allocas{ordinal, lost};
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
  module->print(output, nullptr);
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
  json::Object report{
      {"schema_version", 1},
      {"record_layout_version", 1},
      {"prototype_only", true},
      {"batch_records", BatchRecords.getValue()},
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
      {"observer_selection_basis",
       commonPlan && !collectPayload
           ? "timing_view_without_payload_support_observers"
           : "native_dependency_footprint_else_timing_view"},
      {"observer_selection",
       commonPlan && !collectPayload
           ? "first_threads_timing_only_without_payload_support_observers"
           : "full_cta_for_native_async_matrix_else_first_threads"},
      {"dependency_footprint_complete", Actors == blockActors},
      {"group_matrix", GroupMatrix.getValue()},
      {"compute_operand_fence_version", 1},
      {"native_origin_marker_version", 1},
      {"compact_programs", CompactPrograms.getValue()},
      {"word_layout", "program/logical_word/actor"},
      {"segment_words", SegmentWords},
      {"observer", "actual flattened CTA thread per program"},
      {"sites", std::move(inventory)},
      {"source_cost_qualified", false},
      {"epoch_qualified", false}};
  if (commonPlan) {
    report["observation_inventory"] = retainedJSON(commonInventoryText);
    report["event_plan"] = retainedJSON(commonPlanText);
    report["native_payloads_requested"] = collectPayload;
  }
  manifest << formatv("{0:2}\n", json::Value(std::move(report)));
  manifest.close();
  if (manifest.has_error()) {
    errs() << "Failed writing complete manifest\n";
    return 5;
  }
  return 0;
}
