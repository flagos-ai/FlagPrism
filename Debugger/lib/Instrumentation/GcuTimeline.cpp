#include "Debugger/Instrumentation/GcuTimeline.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <optional>

using namespace mlir;
namespace mlir::flagtree::debugger {
namespace {
constexpr uint32_t Words = 32;
constexpr uint32_t Magic = 0x46504733;
constexpr uint32_t SealLow = 0x55543033;
constexpr uint32_t SealHigh = 0x46504743;

enum Kind : uint32_t {
  Submit = 1,
  Wait = 2,
  Compute = 3,
  Barrier = 4,
  Region = 5
};
struct Site {
  Operation *op;
  uint32_t id;
  Kind kind;
  Value queue;
  Value queueIndex;
  Value destination;
  Value source;
  Value secondarySource = {};
  Value thirdSource = {};
  Operation *end = nullptr;
  bool phase = false;
  uint32_t phaseClass = 0;
  bool context = false;
  uint32_t legacyId = 0;
};

// Bound the retained records in one execution without changing the public
// capacity. Unknown control flow deliberately keeps the requested allocation.
// In straight-line kernels and constant-trip structured loops, reserving the
// entire user capacity otherwise consumes local memory that cannot be written.
uint32_t privateRecordCapacity(func::FuncOp function, ArrayRef<Site> sites,
                               uint32_t capacity) {
  if (!function.getBody().hasOneBlock() ||
      function.front().getTerminator()->getNumSuccessors())
    return capacity;
  uint64_t total = 0;
  for (const Site &site : sites) {
    uint64_t executions = 1;
    for (Operation *parent = site.op->getParentOp(); parent != function;
         parent = parent->getParentOp()) {
      if (!parent || !site.op->getBlock()->getParent()->hasOneBlock())
        return capacity;
      for (mlir::Region &region : parent->getRegions())
        if (!region.empty() &&
            (!region.hasOneBlock() ||
             region.front().getTerminator()->getNumSuccessors()))
          return capacity;
      if (auto loop = dyn_cast<scf::ForOp>(parent)) {
        APInt lower, upper, step;
        if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) ||
            !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
            !matchPattern(loop.getStep(), m_ConstantInt(&step)) ||
            lower.getBitWidth() > 64 || upper.getBitWidth() > 64 ||
            step.getBitWidth() > 64 || step.getSExtValue() <= 0)
          return capacity;
        // The SDK lowers index to 32 bits. Restrict the proof to nonnegative
        // bounds/steps whose last increment cannot wrap; signed and unsigned
        // loop comparisons then agree. Other loops keep the full allocation.
        if (lower.isNegative() || upper.isNegative() ||
            lower.getActiveBits() > 31 || upper.getActiveBits() > 31 ||
            step.getActiveBits() > 31 ||
            upper.getSExtValue() > 0x7fffffffLL - step.getSExtValue())
          return capacity;
        // Widen before subtraction, including extreme signed index bounds.
        APInt distance = upper.sext(65) - lower.sext(65);
        uint64_t trips = 0;
        if (distance.isStrictlyPositive()) {
          APInt stride = step.sext(65);
          APInt rounded = (distance + stride - 1).udiv(stride);
          trips = rounded.getLimitedValue(capacity);
        }
        executions = std::min<uint64_t>(capacity, executions * trips);
      } else if (!isa<scf::IfOp, scf::ExecuteRegionOp>(parent)) {
        return capacity;
      }
    }
    total = std::min<uint64_t>(capacity, total + executions);
  }
  return std::max<uint32_t>(1, total);
}

llvm::Error error(llvm::Twine message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}
std::string printed(Location location) {
  std::string value;
  llvm::raw_string_ostream out(value);
  location.print(out);
  return value;
}
std::string printed(Type type) {
  std::string value;
  llvm::raw_string_ostream out(value);
  type.print(out);
  return value;
}

// These are actual SDK execution primitives, not source/operator-name lists.
// An unrecognized primitive stays visible in the manifest and cannot silently
// acquire a completion/dependency contract.
std::optional<Site> classify(Operation *op, uint32_t id) {
  StringRef name = op->getName().getStringRef();
  if (auto dma = dyn_cast<memref::DmaStartOp>(op)) {
    if (dma.getTagIndices().size() != 1)
      return std::nullopt;
    return Site{op,
                id,
                Submit,
                dma.getTagMemRef(),
                dma.getTagIndices().front(),
                dma.getDstMemRef(),
                dma.getSrcMemRef()};
  }
  if (name == "memref.dma_wait") {
    if (op->getNumOperands() != 3 ||
        !isa<MemRefType>(op->getOperand(0).getType()) ||
        !op->getOperand(1).getType().isIndex())
      return std::nullopt;
    return Site{op, id, Wait, op->getOperand(0), op->getOperand(1), {}, {}};
  }
  if (name == "memref_ext.slice_start" ||
      name == "memref_ext.slice_pad_start" ||
      name == "memref_ext.slice_deslice_start" ||
      name == "memref_ext.deslice_start" || name == "memref_ext.memset_start" ||
      name == "memref_ext.transpose_start" ||
      name == "memref_ext.broadcast_start") {
    unsigned count = op->getNumOperands();
    if (count < 4 || !isa<MemRefType>(op->getOperand(0).getType()) ||
        !isa<MemRefType>(op->getOperand(count - 2).getType()) ||
        !op->getOperand(count - 1).getType().isIndex())
      return std::nullopt;
    Value source =
        name == "memref_ext.memset_start" ? Value{} : op->getOperand(1);
    if (source && !isa<MemRefType>(source.getType()))
      return std::nullopt;
    return Site{op,
                id,
                Submit,
                op->getOperand(count - 2),
                op->getOperand(count - 1),
                op->getOperand(0),
                source};
  }
  if (name == "gcu.matmul") {
    if (op->getNumOperands() < 3)
      return std::nullopt;
    for (Value value : op->getOperands())
      if (!isa<MemRefType>(value.getType()))
        return std::nullopt;
    // Actual SDK operand order is accumulator/output, left, right. This
    // bracket is not a physical engine-busy or completion measurement.
    return Site{op,
                id,
                Compute,
                {},
                {},
                op->getOperand(0),
                op->getOperand(1),
                op->getOperand(2),
                op->getNumOperands() >= 4 ? op->getOperand(3) : Value{}};
  }
  if (name == "gpu.barrier")
    return Site{op, id, Barrier, {}, {}, {}, {}};
  return std::nullopt;
}

void collectSites(func::FuncOp function, uint32_t maxRegions,
                  SmallVectorImpl<Site> &sites, llvm::json::Array &unknown,
                  llvm::json::Array &unselectedRegions,
                  uint32_t &selectedRegions) {
  function.walk([&](Operation *op) {
    if (auto site = classify(op, sites.size() + 1))
      sites.push_back(*site);
    else {
      StringRef name = op->getName().getStringRef();
      if (name.starts_with("memref_ext.") || name == "memref.dma_start")
        unknown.push_back(llvm::json::Object{
            {"operation", name.str()}, {"location", printed(op->getLoc())}});
    }
  });
  function.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "gcu.border")
      return;
    auto enter = op->getAttrOfType<StringAttr>("enter");
    if (!enter || enter.getValue() != "triton_gcu.elementwise_fusion_region")
      return;
    unsigned depth = 1;
    Operation *end = nullptr;
    bool phase = false;
    uint32_t phaseClass = 0;
    for (Operation *next = op->getNextNode(); next;
         next = next->getNextNode()) {
      if (next->getName().getStringRef() != "gcu.border")
        continue;
      if (auto nested = next->getAttrOfType<StringAttr>("enter"))
        if (nested.getValue() == enter.getValue())
          ++depth;
      if (auto leave = next->getAttrOfType<StringAttr>("leave"))
        if (leave.getValue() == enter.getValue() && --depth == 0) {
          end = next;
          break;
        }
    }
    if (!end) {
      unknown.push_back(llvm::json::Object{
          {"operation", "unpaired_elementwise_fusion_region"},
          {"location", printed(op->getLoc())}});
      return;
    }
    if (selectedRegions == maxRegions) {
      unselectedRegions.push_back(printed(op->getLoc()));
      return;
    }
    ++selectedRegions;
    sites.push_back(Site{op,
                         static_cast<uint32_t>(sites.size() + 1),
                         Region,
                         {},
                         {},
                         {},
                         {},
                         {},
                         {},
                         end});
  });
}

// A source-owned scalar/vector computation outside an existing fusion or
// reduction container. Integer address/setup arithmetic is not a math phase.
bool sourceMath(Operation *op) {
  auto id = op->getAttrOfType<IntegerAttr>("flagtree.debug.op_id");
  if (!id || id.getValue().isNegative() || id.getValue().isZero())
    return false;
  StringRef name = op->getName().getStringRef();
  if (name.starts_with("math."))
    return true;
  if (!name.starts_with("arith.") || name == "arith.constant")
    return false;
  auto floating = [](Type type) {
    if (auto shaped = dyn_cast<ShapedType>(type))
      type = shaped.getElementType();
    return isa<FloatType>(type);
  };
  return llvm::any_of(op->getOperandTypes(), floating) ||
         llvm::any_of(op->getResultTypes(), floating);
}

bool nativeExecution(Operation *op) {
  StringRef name = op->getName().getStringRef();
  return name.starts_with("gcu.") && name != "gcu.border" &&
         name != "gcu.ptr2int" && name != "gcu.int2ptr" &&
         name != "gcu.ptr2memref" && name != "gcu.memref2ptr" &&
         !op->getNumRegions() && !op->getNumSuccessors() &&
         !op->hasTrait<OpTrait::IsTerminator>();
}

Operation *pairedBorder(Operation *begin, StringRef tag) {
  unsigned depth = 1;
  for (Operation *next = begin->getNextNode(); next;
       next = next->getNextNode()) {
    if (next->getName().getStringRef() != "gcu.border")
      continue;
    if (auto enter = next->getAttrOfType<StringAttr>("enter"))
      if (enter.getValue() == tag)
        ++depth;
    if (auto leave = next->getAttrOfType<StringAttr>("leave"))
      if (leave.getValue() == tag && --depth == 0)
        return next;
  }
  return nullptr;
}

uint32_t contextBorderClass(Operation *op) {
  if (op->getName().getStringRef() != "gcu.border")
    return 0;
  auto enter = op->getAttrOfType<StringAttr>("enter");
  if (!enter)
    return 0;
  StringRef tag = enter.getValue();
  if (tag == "tt.reduce")
    return 5;
  if (tag == "tt.scan" || tag == "tt.associative_scan")
    return 6;
  if (tag == "tt.histogram")
    return 7;
  return 0;
}

void addPhaseContexts(func::FuncOp function, uint32_t maxRegions,
                      SmallVectorImpl<Site> &sites, llvm::json::Array &unknown,
                      llvm::json::Array &unselected, uint32_t &selected,
                      const llvm::DenseMap<Operation *, uint32_t> &order) {
  SmallVector<Site> containers;
  for (const Site &site : sites)
    if (site.end)
      containers.push_back(site);
  function.walk([&](Operation *op) {
    uint32_t category = contextBorderClass(op);
    if (!category)
      return;
    StringRef tag = op->getAttrOfType<StringAttr>("enter").getValue();
    Operation *end = pairedBorder(op, tag);
    if (!end) {
      unknown.push_back(
          llvm::json::Object{{"operation", tag.str()},
                             {"reason", "unpaired_compute_context"},
                             {"location", printed(op->getLoc())}});
      return;
    }
    Site site{op,     static_cast<uint32_t>(sites.size() + 1),
              Region, {},
              {},     {},
              {},     {},
              {},     end};
    site.phase = true;
    site.phaseClass = category;
    site.context = true;
    containers.push_back(site);
    if (selected == maxRegions) {
      unselected.push_back(printed(op->getLoc()));
      return;
    }
    ++selected;
    sites.push_back(site);
  });
  function.walk([&](Operation *op) {
    if ((!sourceMath(op) && !nativeExecution(op)) || classify(op, 0))
      return;
    uint32_t current = order.lookup(op);
    for (const Site &container : containers)
      if (order.lookup(container.op) <= current &&
          current <= order.lookup(container.end))
        return;
    if (selected == maxRegions) {
      unselected.push_back(printed(op->getLoc()));
      return;
    }
    ++selected;
    Site site{op,     static_cast<uint32_t>(sites.size() + 1),
              Region, {},
              {},     {},
              {},     {},
              {},     op};
    site.phase = true;
    site.phaseClass =
        nativeExecution(op)
            ? (op->getName().getStringRef() == "gcu.mfence" ? 4 : 8)
            : 3;
    site.context = true;
    sites.push_back(site);
  });
}

// Available compiler facts. No level, budget selection or phase partition is
// applied here; the common Python policy alone selects observation events.
SmallVector<Site> availableSites(func::FuncOp function) {
  SmallVector<Site> sites;
  function.walk([&](Operation *op) {
    if (auto primitive = classify(op, sites.size() + 1)) {
      sites.push_back(*primitive);
      return;
    }
    auto enter = op->getAttrOfType<StringAttr>("enter");
    uint32_t category = contextBorderClass(op);
    bool fusion =
        enter && enter.getValue() == "triton_gcu.elementwise_fusion_region";
    if (category || fusion) {
      Operation *end = pairedBorder(op, enter.getValue());
      if (!end)
        return;
      Site site{op,     static_cast<uint32_t>(sites.size() + 1),
                Region, {},
                {},     {},
                {},     {},
                {},     end};
      site.context = true;
      site.phase = true;
      site.phaseClass = category ? category : 3;
      sites.push_back(site);
      return;
    }
    if (!sourceMath(op) && !nativeExecution(op))
      return;
    Site site{op,     static_cast<uint32_t>(sites.size() + 1),
              Region, {},
              {},     {},
              {},     {},
              {},     op};
    site.context = true;
    site.phase = true;
    site.phaseClass = op->getName().getStringRef() == "gcu.mfence" ? 4 : 3;
    sites.push_back(site);
  });
  return sites;
}
std::string inputDigest(StringRef input) {
  auto hash = llvm::SHA256::hash(llvm::ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(input.data()), input.size()));
  return llvm::toHex(hash, true);
}
std::string anchor(Operation *op, bool end,
                   const llvm::DenseMap<Operation *, uint32_t> &order) {
  return (end ? "after:" : "before:") + std::to_string(order.lookup(op));
}
bool knownExternArithmetic(Operation *op) {
  if (op->getName().getStringRef() != "gcu.extern_elementwise_op" ||
      op->getNumOperands() != 3 || op->getNumResults() != 1)
    return false;
  auto symbol = op->getAttrOfType<StringAttr>("symbol");
  if (!symbol)
    if (auto properties =
            dyn_cast_or_null<DictionaryAttr>(op->getPropertiesAsAttribute()))
      symbol = properties.getAs<StringAttr>("symbol");
  // The installed SDK CombineMACPattern constructs this exact arithmetic
  // primitive from AddFOp/MulFOp with pure=true. No other extern is inferred
  // pure from its namespace, signature or elementwise spelling alone.
  if (!symbol || symbol.getValue() != "__gcu_mac_fp32")
    return false;
  auto result = dyn_cast<VectorType>(op->getResult(0).getType());
  return result && result.getElementType().isF32() &&
         llvm::all_of(op->getOperandTypes(),
                      [&](Type type) { return type == result; });
}

StringRef commonRole(const Site &site) {
  if (site.kind == Submit)
    return "submit";
  if (site.kind == Wait)
    return "wait";
  if (site.kind == Compute)
    return "matrix";
  if (site.kind == Barrier || site.phaseClass == 4)
    return "sync";
  if (site.phaseClass == 5 || site.phaseClass == 7)
    return "reduction";
  if (site.phaseClass == 6)
    return "scan";
  if (nativeExecution(site.op) && !knownExternArithmetic(site.op))
    return "unknown";
  return "compute";
}
StringRef commonSemantics(const Site &site) {
  if (site.kind == Submit || site.kind == Compute)
    return "issue";
  if (site.kind == Wait || site.kind == Barrier)
    return "wait_bracket";
  return "observer_region_elapsed";
}
// MLIR callsite locations are callee-first. Preserve one actual lineage in
// inner-to-outer order, including named wrappers. Distinct fused alternatives
// are not concatenated into an invented call chain; the raw location remains
// separately retained in the complete original-operation inventory.
bool sourceLineage(Location loc, SmallVectorImpl<FileLineColLoc> &frames,
                   unsigned depth = 0) {
  if (depth > 64)
    return false;
  if (auto position = dyn_cast<FileLineColLoc>(loc)) {
    if (position.getLine())
      frames.push_back(position);
  } else if (auto named = dyn_cast<NameLoc>(loc)) {
    return sourceLineage(named.getChildLoc(), frames, depth + 1);
  } else if (auto call = dyn_cast<CallSiteLoc>(loc)) {
    return sourceLineage(call.getCallee(), frames, depth + 1) &&
           sourceLineage(call.getCaller(), frames, depth + 1);
  } else if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location candidate : fused.getLocations()) {
      SmallVector<FileLineColLoc> branch;
      if (!sourceLineage(candidate, branch, depth + 1))
        return false;
      if (!branch.empty()) {
        frames.append(branch.begin(), branch.end());
        break;
      }
    }
  }
  return true;
}
llvm::json::Object sourcePosition(FileLineColLoc loc) {
  return llvm::json::Object{{"file", loc.getFilename().getValue().str()},
                            {"line", loc.getLine()},
                            {"column", loc.getColumn()}};
}
// Project a candidate to the original sibling span containing its operation.
// Child regions may lower into loops/branches, but membership here is lexical
// ownership only: it never claims that every descendant executes dynamically.
bool inPairedSiblingSpan(Operation *begin, Operation *end, Operation *child) {
  if (!begin || !end || !child || begin == end ||
      begin->getBlock() != end->getBlock())
    return false;
  Block *block = begin->getBlock();
  while (child && child->getBlock() != block)
    child = child->getParentOp();
  if (!child)
    return false;
  for (Operation *member = begin->getNextNode(); member && member != end;
       member = member->getNextNode())
    if (member == child)
      return true;
  return false;
}

llvm::json::Object
observationInventory(func::FuncOp function, StringRef input,
                     ArrayRef<Site> sites,
                     const llvm::DenseMap<Operation *, uint32_t> &order) {
  llvm::DenseMap<Block *, uint32_t> blocks;
  function.walk([&](Operation *op) {
    if (op->getBlock() && !blocks.count(op->getBlock()))
      blocks[op->getBlock()] = blocks.size();
  });
  llvm::json::Array rows, operations;
  function.walk([&](Operation *op) {
    llvm::json::Object row{{"operation_index", order.lookup(op)},
                           {"operation", op->getName().getStringRef().str()},
                           {"parent_operation_index",
                            op == function.getOperation()
                                ? int64_t(-1)
                                : int64_t(order.lookup(op->getParentOp()))},
                           {"location", printed(op->getLoc())}};
    if (auto source = op->getAttrOfType<IntegerAttr>("flagtree.debug.op_id"))
      row["source_op_id"] = source.getInt();
    operations.push_back(std::move(row));
  });
  for (const Site &site : sites) {
    Operation *last = site.end ? site.end : site.op;
    llvm::json::Array path, parents, payload;
    SmallVector<std::pair<Operation *, Block *>> ancestry;
    for (Operation *child = site.op, *owner = child->getParentOp();
         owner && owner != function;
         child = owner, owner = owner->getParentOp())
      ancestry.emplace_back(owner, child->getBlock());
    for (auto [owner, arm] : llvm::reverse(ancestry))
      path.push_back("operation:" + std::to_string(order.lookup(owner)) +
                     ":block:" + std::to_string(blocks.lookup(arm)));
    for (const Site &parent : sites) {
      if (!parent.end || parent.end == parent.op || parent.id == site.id)
        continue;
      if (inPairedSiblingSpan(parent.op, parent.end, site.op) &&
          inPairedSiblingSpan(parent.op, parent.end, last))
        parents.push_back(parent.id);
    }
    if (site.queue) {
      payload.push_back(
          llvm::json::Object{{"name", "queue_address"}, {"type", "u64"}});
      payload.push_back(
          llvm::json::Object{{"name", "queue_index"}, {"type", "u32"}});
    }
    for (auto [name, value] :
         {std::pair<StringRef, Value>{"destination_address", site.destination},
          {"source_address", site.source},
          {"secondary_source_address", site.secondarySource},
          {"third_source_address", site.thirdSource}})
      if (value)
        payload.push_back(
            llvm::json::Object{{"name", name.str()}, {"type", "u64"}});
    bool container = site.end && site.end != site.op;
    llvm::json::Object row{{"id", site.id},
                           {"order", order.lookup(site.op)},
                           {"block", "block:" + std::to_string(blocks.lookup(
                                                    site.op->getBlock()))},
                           {"subject", "work_item_0_first_last_program"},
                           {"control_path", std::move(path)},
                           {"parents", std::move(parents)},
                           {"kind", container ? "source_region" : "native"},
                           {"role", commonRole(site).str()},
                           {"semantics", commonSemantics(site).str()},
                           {"begin_anchor", anchor(site.op, false, order)},
                           {"end_anchor", anchor(last, true, order)},
                           {"payload_fields", std::move(payload)},
                           {"source", nullptr}};
    if (container) {
      if (contextBorderClass(site.op)) {
        row["region_kind"] = "operation";
        row["atomic_scope_evidence"] =
            llvm::json::Object{{"kind", "paired_source_operation_boundary"},
                               {"begin_anchor", anchor(site.op, false, order)},
                               {"end_anchor", anchor(last, true, order)}};
      } else {
        // This is a real compiler fusion envelope, not a claimed single source
        // statement/operation. Keep its exact IR tag and paired boundary proof.
        auto tag = site.op->getAttrOfType<StringAttr>("enter");
        row["region_kind"] = "compiler_region";
        row["compiler_region_evidence"] =
            llvm::json::Object{{"kind", "paired_compiler_region_boundary_v1"},
                               {"begin_anchor", anchor(site.op, false, order)},
                               {"end_anchor", anchor(last, true, order)},
                               {"tag", tag.getValue().str()}};
      }
    }
    SmallVector<FileLineColLoc> frames;
    if (sourceLineage(site.op->getLoc(), frames) && !frames.empty()) {
      llvm::json::Array inlineChain;
      for (FileLineColLoc caller : llvm::drop_begin(frames))
        inlineChain.push_back(sourcePosition(caller));
      auto source = sourcePosition(frames.front());
      source["inline_chain"] = std::move(inlineChain);
      if (auto id = site.op->getAttrOfType<IntegerAttr>("flagtree.debug.op_id"))
        if (id.getInt() > 0)
          source["operation_id"] = id.getInt();
      row["source"] = std::move(source);
    }
    rows.push_back(std::move(row));
  }
  return llvm::json::Object{{"schema_version", 1},
                            {"input_sha256", inputDigest(input)},
                            {"sites", std::move(rows)},
                            {"static_operations", std::move(operations)},
                            {"static_inventory_semantics",
                             "original_IR_not_dynamic_execution_proof"}};
}

// Stage containers preserve every selected execution primitive and stay within
// one straight-line block. Control operations split stages: no branch/loop is
// moved across a clock bracket. Transfers include both submission and waiting;
// this is elapsed observer time, never engine-busy or exclusive source cost.
SmallVector<Site>
phaseSites(ArrayRef<Site> input,
           const llvm::DenseMap<Operation *, uint32_t> &order) {
  SmallVector<Site> ordered, result;
  // Overview times the enclosing computation once. Detailed keeps all child
  // records; the complete inventory below retains their membership in either.
  for (const Site &site : input) {
    bool contained = false;
    Site candidate = site;
    uint32_t first = order.lookup(site.op);
    uint32_t last = order.lookup(site.end ? site.end : site.op);
    for (const Site &parent : input) {
      if (!parent.end || parent.op == site.op)
        continue;
      uint32_t outerFirst = order.lookup(parent.op),
               outerLast = order.lookup(parent.end);
      if (outerFirst <= first && last <= outerLast &&
          (outerFirst < first || last < outerLast)) {
        contained = true;
        break;
      }
    }
    if (!contained) {
      for (const Site &member : input)
        if (candidate.phaseClass < 5 && member.phaseClass >= 5 &&
            member.phaseClass <= 7 && first <= order.lookup(member.op) &&
            order.lookup(member.end ? member.end : member.op) <= last)
          candidate.phaseClass = member.phaseClass;
      ordered.push_back(candidate);
    }
  }
  llvm::sort(ordered, [&](const Site &a, const Site &b) {
    return order.lookup(a.op) < order.lookup(b.op);
  });
  auto category = [](const Site &s) -> uint32_t {
    if (s.phaseClass)
      return s.phaseClass;
    return s.kind == Submit || s.kind == Wait ? 1
           : s.kind == Compute                ? 2
           : s.kind == Region                 ? 3
                                              : 4;
  };
  for (const Site &site : ordered) {
    uint32_t group = category(site);
    bool merge = !result.empty() && result.back().phaseClass == group &&
                 group != 4 &&
                 result.back().op->getBlock() == site.op->getBlock();
    if (merge) {
      Operation *last = result.back().end;
      bool reaches = false;
      for (Operation *next = last->getNextNode(); next;
           next = next->getNextNode()) {
        if (next == site.op) {
          reaches = true;
          break;
        }
        if (next->getNumRegions() || next->getNumSuccessors() ||
            next->hasTrait<OpTrait::IsTerminator>())
          break;
      }
      merge = reaches;
    }
    if (merge) {
      result.back().end = site.end ? site.end : site.op;
    } else {
      Site stage = site;
      stage.id = result.size() + 1;
      stage.kind = Region;
      stage.queue = stage.queueIndex = stage.destination = stage.source = {};
      stage.secondarySource = stage.thirdSource = {};
      stage.end = site.end ? site.end : site.op;
      stage.phase = true;
      stage.phaseClass = group;
      result.push_back(stage);
    }
  }
  return result;
}

llvm::json::Object
sourceMembership(const Site &site,
                 const llvm::DenseMap<Operation *, uint32_t> &original,
                 uint32_t &work, uint64_t &detailBytes) {
  llvm::json::Array members, controls;
  bool exceeded = false;
  StringRef reason = "source_member_budget_exceeded";
  auto escapedSize = [](StringRef value) -> uint64_t {
    uint64_t bytes = 0;
    for (unsigned char byte : value.bytes())
      bytes += byte < 32 ? 6 : (byte == '"' || byte == '\\') ? 2 : 1;
    return bytes;
  };
  auto describe = [&](Operation *op) {
    if (++work > 100000 || members.size() >= 8192) {
      exceeded = true;
      return;
    }
    auto found = original.find(op);
    if (found == original.end())
      return;
    StringRef operation = op->getName().getStringRef();
    auto coordinate = op->getLoc()->findInstanceOf<FileLineColLoc>();
    StringRef filename =
        coordinate ? coordinate.getFilename().getValue() : StringRef();
    if (operation.size() > 1024 || filename.size() > 4096) {
      exceeded = true;
      reason = "source_member_text_budget_exceeded";
      return;
    }
    uint64_t estimate = 256 + escapedSize(operation) + escapedSize(filename);
    if (estimate >
        4 * 1024 * 1024 - std::min<uint64_t>(detailBytes, 4 * 1024 * 1024)) {
      exceeded = true;
      reason = "source_member_text_budget_exceeded";
      return;
    }
    detailBytes += estimate;
    auto opId = op->getAttrOfType<IntegerAttr>("flagtree.debug.op_id");
    auto scope = op->getAttrOfType<IntegerAttr>("flagtree.debug.scope_id");
    auto validId = [](IntegerAttr value) -> int64_t {
      if (!value || value.getValue().getActiveBits() > 31 ||
          value.getValue().isNegative())
        return 0;
      return value.getInt();
    };
    llvm::json::Object item{{"operation_index", found->second},
                            {"operation", operation.str()},
                            {"source_op_id", validId(opId)},
                            {"scope_id", validId(scope)}};
    // Extract one real file coordinate without recursively expanding a fused
    // location DAG. Additional original identities remain explicit members.
    if (coordinate) {
      item["file"] = filename.str();
      item["line"] = coordinate.getLine();
      item["column"] = coordinate.getColumn();
    }
    members.push_back(std::move(item));
  };
  if (site.end) {
    for (Operation *op = site.phase ? site.op : site.op->getNextNode();
         op && (site.phase || op != site.end); op = op->getNextNode()) {
      if (exceeded)
        break;
      op->walk([&](Operation *member) {
        describe(member);
        return exceeded ? WalkResult::interrupt() : WalkResult::advance();
      });
      if (site.phase && op == site.end)
        break;
    }
  } else {
    describe(site.op);
  }
  for (Operation *parent = site.op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (++work > 100000) {
      exceeded = true;
      break;
    }
    StringRef name = parent->getName().getStringRef();
    if (name != "scf.for" && name != "scf.while" && name != "scf.if")
      continue;
    auto ref = original.find(parent);
    if (ref == original.end() || controls.size() >= 64) {
      exceeded = true;
      break;
    }
    if (detailBytes > 4 * 1024 * 1024 - 128) {
      exceeded = true;
      reason = "source_member_text_budget_exceeded";
      break;
    }
    detailBytes += 128;
    controls.push_back(llvm::json::Object{{"operation_index", ref->second},
                                          {"operation", name.str()}});
  }
  return llvm::json::Object{
      {"schema_version", 1},
      {"status",
       exceeded ? "unverified" : "original_execution_members_indexed"},
      {"reason", exceeded ? reason : StringRef()},
      {"members", std::move(members)},
      {"enclosing_controls", std::move(controls)},
      {"source_exclusive_cost_qualified", false}};
}

struct Recorder {
  OpBuilder b;
  Location loc;
  Value ring, cursor, selected, program, physical;
  uint32_t capacity;
  uint32_t words = Words;
  uint32_t headerWords = 8;
  bool anchoredLow = false;

  Value i32(uint32_t value) {
    return b.create<arith::ConstantIntOp>(loc, value, 32);
  }
  Value index(int64_t value) {
    return b.create<arith::ConstantIndexOp>(loc, value);
  }
  Value as32(Value value) {
    if (value.getType().isIndex())
      return b.create<arith::IndexCastOp>(loc, b.getI32Type(), value);
    return value;
  }
  SmallVector<Value, 2> split(Value value) {
    if (value.getType().isIndex())
      value = b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
    Value low = b.create<LLVM::TruncOp>(loc, b.getI32Type(), value);
    Value shift = b.create<LLVM::ConstantOp>(loc, b.getI64Type(),
                                             b.getI64IntegerAttr(32));
    Value high = b.create<LLVM::LShrOp>(loc, value, shift);
    return {low, b.create<LLVM::TruncOp>(loc, b.getI32Type(), high)};
  }
  SmallVector<Value, 3> clock(uint32_t site, bool atEnd, bool anchor = false) {
    auto clockLoc = FileLineColLoc::get(b.getContext(),
                                        anchor ? "__flagprism_gcu_anchor_v1__"
                                               : "__flagprism_gcu_clock_v1__",
                                        site, atEnd ? 2 : 1);
    auto identityLoc = FileLineColLoc::get(
        b.getContext(),
        anchor ? "__flagprism_gcu_anchor_v1__" : "__flagprism_gcu_clock_v1__",
        site, atEnd ? 4 : 3);
    auto read = b.create<scf::IfOp>(
        loc, TypeRange{b.getI32Type(), b.getI32Type(), b.getI32Type()},
        selected, true);
    OpBuilder::InsertionGuard insertion(b);
    b.setInsertionPointToStart(read.thenBlock());
    SmallVector<Value, 2> words;
    if (anchoredLow && !anchor) {
      Value low =
          b.create<LLVM::CallOp>(clockLoc, TypeRange{b.getI32Type()},
                                 "flagprism_gcu_clock_low32_v1", ValueRange{})
              ->getResult(0);
      words = {low, i32(0)};
    } else {
      Value value =
          b.create<LLVM::CallOp>(clockLoc, TypeRange{b.getI64Type()},
                                 "_ZN4tops12global_timerEv", ValueRange{})
              ->getResult(0);
      words = split(value);
    }
    Value identity =
        b.create<LLVM::CallOp>(identityLoc, TypeRange{b.getI32Type()},
                               "flagprism_gcu_clock_identity_v1", ValueRange{})
            ->getResult(0);
    b.create<scf::YieldOp>(loc, ValueRange{words[0], words[1], identity});
    b.setInsertionPointToStart(read.elseBlock());
    Value zero = i32(0);
    b.create<scf::YieldOp>(loc, ValueRange{zero, zero, zero});
    return {read->getResult(0), read->getResult(1), read->getResult(2)};
  }
  SmallVector<Value, 2> pointer(Value memref, bool includeOffset) {
    if (!memref)
      return {i32(0), i32(0)};
    auto element = cast<MemRefType>(memref.getType()).getElementType();
    if (!element.isIntOrFloat() || element.getIntOrFloatBitWidth() % 8)
      return {i32(0), i32(0)};
    // Private tag storage becomes !gcu.dte during SDK lowering. Extract its
    // index-sized local identity without creating a typed base-buffer result
    // that would incorrectly retain the original i32 element type.
    if (!includeOffset)
      return split(
          b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, memref));
    // GCU300 has 32-bit index but wider global pointers. Routing a pointer
    // through index silently truncates it (and index_cast sign-extends it).
    // Use the SDK's actual 64-bit pointer conversion on the zero-offset base,
    // then add the descriptor offset without narrowing the pointer itself.
    auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, memref);
    Type pointerType =
        parseType("!gcu.ptr<" + printed(element) + ">", b.getContext());
    OperationState toPointer(loc, "gcu.memref2ptr");
    toPointer.addOperands(metadata.getBaseBuffer());
    toPointer.addTypes(pointerType);
    Value pointer = b.create(toPointer)->getResult(0);
    OperationState toInteger(loc, "gcu.ptr2int");
    toInteger.addOperands(pointer);
    toInteger.addTypes(b.getI64Type());
    Value base = b.create(toInteger)->getResult(0);
    if (includeOffset) {
      auto type = cast<MemRefType>(memref.getType());
      unsigned bytes = type.getElementType().getIntOrFloatBitWidth() / 8;
      Value offset = b.create<arith::IndexCastOp>(loc, b.getI64Type(),
                                                  metadata.getOffset());
      offset = b.create<arith::MulIOp>(
          loc, offset, b.create<arith::ConstantIntOp>(loc, bytes, 64));
      base = b.create<arith::AddIOp>(loc, base, offset);
    }
    return split(base);
  }
  void store(Value offset, Value value) {
    b.create<memref::StoreOp>(loc, value, ring, ValueRange{offset});
  }
  void field(Value base, uint32_t field, Value value) {
    store(b.create<arith::AddIOp>(loc, base, index(field)), value);
  }
  Value space(Value value) {
    if (!value)
      return i32(0xffffffff);
    auto type = cast<MemRefType>(value.getType());
    auto element = type.getElementType();
    if (!element.isIntOrFloat() || element.getIntOrFloatBitWidth() % 8)
      return i32(0xffffffff);
    Attribute space = type.getMemorySpace();
    if (!space)
      return i32(0);
    if (auto integer = dyn_cast<IntegerAttr>(space))
      return integer.getValue().getActiveBits() <= 32
                 ? i32(static_cast<uint32_t>(integer.getValue().getZExtValue()))
                 : i32(0xffffffff);
    return i32(0xffffffff);
  }
  // No DMA, global load/store, wait or barrier is emitted here. Local writes
  // retain the observation until a single publication at the original return.
  void record(const Site &site, Value beginLow, Value beginHigh,
              Value beginIdentity, Value endLow, Value endHigh,
              Value endIdentity) {
    auto guard = b.create<scf::IfOp>(loc, selected, false);
    OpBuilder::InsertionGuard insertion(b);
    b.setInsertionPointToStart(guard.thenBlock());
    Value sequence =
        b.create<memref::LoadOp>(loc, cursor, ValueRange{index(0)});
    Value saturated = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              sequence, i32(0x7fffffff));
    Value next = b.create<arith::SelectOp>(
        loc, saturated, sequence,
        b.create<arith::AddIOp>(loc, sequence, i32(1)));
    b.create<memref::StoreOp>(loc, next, cursor, ValueRange{index(0)});
    Value room = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                         sequence, i32(capacity));
    auto retain = b.create<scf::IfOp>(loc, room, false);
    b.setInsertionPointToStart(retain.thenBlock());
    Value ordinal =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), sequence);
    Value base = b.create<arith::AddIOp>(
        loc, b.create<arith::MulIOp>(loc, ordinal, index(words)),
        index(headerWords));
    SmallVector<Value> words(Words, i32(0));
    words[0] = i32(Magic);
    words[1] = i32(site.id);
    words[2] = sequence;
    words[3] = i32(site.kind);
    words[4] = beginLow;
    words[5] = beginHigh;
    words[6] = endLow;
    words[7] = endHigh;
    words[8] = endIdentity;
    words[18] = beginIdentity;
    words[19] = endIdentity;
    if (this->words == Words) {
      words[9] = site.queueIndex ? as32(site.queueIndex) : i32(0xffffffff);
      auto queue = pointer(site.queue, false);
      words[10] = queue[0];
      words[11] = queue[1];
      auto destination = pointer(site.destination, true);
      words[12] = destination[0];
      words[13] = destination[1];
      auto source = pointer(site.source, true);
      words[14] = source[0];
      words[15] = source[1];
      auto secondary = pointer(site.secondarySource, true);
      words[16] = secondary[0];
      words[17] = secondary[1];
      words[20] = space(site.destination);
      words[21] = space(site.source);
      words[22] = space(site.secondarySource);
      words[23] = space(site.thirdSource);
      auto third = pointer(site.thirdSource, true);
      words[28] = third[0];
      words[29] = third[1];
      words[24] = i32(0);
      words[25] = as32(program);
      words[26] = i32(3);
      words[30] = i32(SealLow);
      words[31] = i32(SealHigh);
    } else {
      words[8] = beginIdentity;
      words[9] = endIdentity;
      words[10] = i32(SealLow);
      words[11] = i32(SealHigh);
    }
    for (unsigned field = 0; field < this->words; ++field)
      this->field(base, field, words[field]);
  }
};
} // namespace

llvm::Expected<std::string> indexGcuExecutionOrigins(StringRef input,
                                                     uint32_t maxRegions) {
  if (input.size() > 16 * 1024 * 1024 || maxRegions > 128)
    return error("GCU origin input/region budget exceeded");
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                  LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect,
                  vector::VectorDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  context.loadAllAvailableDialects();
  auto module = parseSourceString<ModuleOp>(input, &context);
  if (!module || (*module)->hasAttr("flagprism.gcu_execution_timeline_version"))
    return error("GCU origins require original, uninstrumented execution IR");
  SmallVector<func::FuncOp> functions;
  llvm::DenseMap<Operation *, uint32_t> original;
  module->walk([&](Operation *op) { original[op] = original.size(); });
  if (original.size() > 100000)
    return error("GCU origin operation budget exceeded");
  module->walk([&](func::FuncOp function) {
    if (!function.isExternal())
      functions.push_back(function);
  });
  if (functions.size() != 1)
    return error("GCU origins require one inlined execution function");
  SmallVector<Site> sites;
  llvm::json::Array unknown, unselected;
  uint32_t selected = 0, work = 0;
  uint64_t detailBytes = 0;
  collectSites(functions.front(), maxRegions, sites, unknown, unselected,
               selected);
  if (sites.empty() || sites.size() > 512)
    return error("GCU origin site budget exceeded");
  llvm::json::Array descriptors;
  for (const Site &site : sites)
    descriptors.push_back(llvm::json::Object{
        {"id", site.id},
        {"kind", static_cast<uint32_t>(site.kind)},
        {"operation", site.op->getName().getStringRef().str()},
        {"location", printed(site.op->getLoc())},
        {"source_membership",
         sourceMembership(site, original, work, detailBytes)}});
  llvm::json::Object report{{"schema_version", 1},
                            {"status", "original_execution_sites_indexed"},
                            {"selected_source_regions", selected},
                            {"sites", std::move(descriptors)},
                            {"native_schedule_qualified", false},
                            {"source_exclusive_cost_qualified", false}};
  std::string output =
      llvm::formatv("{0}", llvm::json::Value(std::move(report))).str();
  if (output.size() > 8 * 1024 * 1024)
    return error("GCU origin output budget exceeded");
  return output;
}

llvm::Expected<std::string> exportGcuObservationInventory(StringRef input) {
  if (input.size() > 16 * 1024 * 1024)
    return error("GCU inventory input exceeds budget");
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                  LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect,
                  vector::VectorDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  context.loadAllAvailableDialects();
  auto module = parseSourceString<ModuleOp>(input, &context);
  if (!module || (*module)->hasAttr("flagprism.gcu_execution_timeline_version"))
    return error("Inventory requires original execution IR");
  llvm::DenseMap<Operation *, uint32_t> order;
  SmallVector<func::FuncOp> functions;
  module->walk([&](Operation *op) { order[op] = order.size(); });
  module->walk([&](func::FuncOp f) {
    if (!f.isExternal())
      functions.push_back(f);
  });
  if (functions.size() != 1 || order.size() > 20000)
    return error("GCU inventory requires one bounded inlined function");
  auto sites = availableSites(functions.front());
  if (sites.empty() || sites.size() > 16384)
    return error("GCU candidate count exceeds budget");
  return llvm::formatv("{0:2}", llvm::json::Value(observationInventory(
                                    functions.front(), input, sites, order)))
      .str();
}

llvm::Expected<GcuExecutionRewrite>
rewriteGcuExecutionTimeline(StringRef input, uint32_t hiddenArgument,
                            uint32_t capacity, uint32_t maxRegions,
                            uint32_t detailLevel, bool includePhaseContext,
                            StringRef eventPlan) {
  std::optional<llvm::json::Value> parsedPlan;
  if (!eventPlan.empty()) {
    auto parsed = llvm::json::parse(eventPlan);
    if (!parsed)
      return parsed.takeError();
    parsedPlan = std::move(*parsed);
    auto *plan = parsedPlan->getAsObject();
    if (!plan || plan->getInteger("schema_version") != 1 ||
        plan->getString("input_sha256") != inputDigest(input))
      return error("GCU event plan input binding mismatch");
    auto *events = plan->getArray("events");
    if (!events || events->empty() || events->size() > 512)
      return error("GCU paired recorder supports 1..512 planned events");
    auto *contract = plan->getObject("record_contract");
    auto *requested =
        contract ? contract->getArray("requested_fields") : nullptr;
    if (!requested)
      return error("Missing common requested record fields");
    bool payload = llvm::any_of(*requested, [](const llvm::json::Value &field) {
      return field.getAsString() == "available_payload";
    });
    for (auto &event : *events) {
      auto *row = event.getAsObject();
      if (!row || !row->getArray("payload_fields") || !row->getString("role") ||
          !row->getString("semantics"))
        return error("Missing planned fields or measurement meaning");
      if (!payload && !row->getArray("payload_fields")->empty())
        return error(
            "Event payload contradicts requested timestamp-only fields");
    }
    // Physical codec follows the requested fields, never the policy level.
    detailLevel = payload ? 2 : 1;
    includePhaseContext = true;
  }
  if (detailLevel != 1 && detailLevel != 2)
    return error("GCU detail level must be 1 or 2");
  if (!maxRegions || maxRegions > 128)
    return error("GCU source-region budget must be in [1,128]");
  if (input.size() > 16 * 1024 * 1024 || !capacity || capacity > 16384)
    return error("GCU execution input/capacity exceeds its budget");
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                  LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect,
                  vector::VectorDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  context.loadAllAvailableDialects();
  auto module = parseSourceString<ModuleOp>(input, &context);
  if (!module)
    return error("Cannot parse actual generic GCU execution IR");
  if ((*module)->hasAttr("flagprism.gcu_execution_timeline_version"))
    return error("GCU execution IR is already instrumented");
  OwningOpRef<ModuleOp> originalModule = cast<ModuleOp>((*module)->clone());
  SmallVector<Operation *> originalOperations;
  module->walk([&](Operation *op) { originalOperations.push_back(op); });
  (*module)->setAttr("flagprism.gcu_execution_timeline_version",
                     IntegerAttr::get(IntegerType::get(&context, 32), 1));
  SmallVector<func::FuncOp> functions;
  module->walk([&](func::FuncOp f) {
    if (!f.isExternal())
      functions.push_back(f);
  });
  if (functions.size() != 1)
    return error("GCU late recorder requires one inlined execution function");
  func::FuncOp function = functions.front();
  if (hiddenArgument >= function.getNumArguments() ||
      hiddenArgument != function.getNumArguments() - 1 ||
      printed(function.getArgument(hiddenArgument).getType()) !=
          "!gcu.ptr<i32>")
    return error("GCU late recorder hidden argument identity/type mismatch");
  SmallVector<Site> sites;
  llvm::json::Array unknown, unselectedRegions;
  uint32_t selectedRegions = 0;
  llvm::DenseMap<Operation *, uint32_t> originalIndices;
  for (auto [number, operation] : llvm::enumerate(originalOperations))
    originalIndices[operation] = number;
  uint32_t legacySiteCount = 0;
  SmallVector<Site> primitiveSites;
  if (parsedPlan) {
    auto available = availableSites(function);
    primitiveSites.append(available.begin(), available.end());
    auto *plan = parsedPlan->getAsObject();
    auto *events = plan->getArray("events");
    llvm::DenseMap<uint32_t, const Site *> candidates;
    for (const Site &site : primitiveSites)
      candidates[site.id] = &site;
    llvm::DenseSet<uint32_t> used, ids;
    for (auto &value : *events) {
      auto *event = value.getAsObject();
      auto id = event->getInteger("event_id");
      auto *members = event->getArray("members");
      auto begin = event->getString("begin_anchor"),
           end = event->getString("end_anchor");
      if (!id || *id <= 0 || *id > 0x7fffffff || !ids.insert(*id).second ||
          !members || members->empty() || !begin || !end)
        return error("GCU recorder needs unique IDs and paired real anchors");
      const Site *first = nullptr, *last = nullptr;
      const Site *payloadOwner = nullptr;
      for (auto &member : *members) {
        auto key = member.getAsInteger();
        if (!key || !candidates.count(*key) || !used.insert(*key).second)
          return error("GCU event has unknown or duplicate compiler member");
        auto *site = candidates.lookup(*key);
        if (anchor(site->op, false, originalIndices) == *begin)
          first = site;
        if (anchor(site->end ? site->end : site->op, true, originalIndices) ==
            *end)
          last = site;
        if (site->queue || site->destination || site->source)
          payloadOwner = site;
      }
      if (!first || !last)
        return error("GCU plan anchor is outside its compiler members");
      Site site = *first;
      site.id = *id;
      site.end = last->end ? last->end : last->op;
      if (site.op->getBlock() != site.end->getBlock() ||
          originalIndices.lookup(site.op) > originalIndices.lookup(site.end))
        return error(
            "GCU event endpoints must bound the same real block execution");
      bool exactContainer =
          first == last && first->end && first->end != first->op;
      if (!exactContainer) {
        for (Operation *op = site.op; op; op = op->getNextNode()) {
          if (op->getNumRegions() || op->getNumSuccessors() ||
              op->hasTrait<OpTrait::IsTerminator>())
            return error("GCU noncontainer plan crosses a control boundary");
          if (op == site.end)
            break;
        }
      }
      auto *fields = event->getArray("payload_fields");
      if (!fields->empty()) {
        if (members->size() != 1 || !payloadOwner)
          return error("GCU dynamic payload requires one original native site");
        for (auto &value : *fields) {
          auto *field = value.getAsObject();
          auto name = field ? field->getString("name") : std::nullopt;
          auto type = field ? field->getString("type") : std::nullopt;
          if (!name || !type ||
              !((*name == "queue_address" && site.queue && *type == "u64") ||
                (*name == "queue_index" && site.queueIndex && *type == "u32") ||
                (*name == "destination_address" && site.destination &&
                 *type == "u64") ||
                (*name == "source_address" && site.source && *type == "u64") ||
                (*name == "secondary_source_address" && site.secondarySource &&
                 *type == "u64") ||
                (*name == "third_source_address" && site.thirdSource &&
                 *type == "u64")))
            return error(
                "GCU payload is unavailable at the native compiler site");
        }
      } else {
        site.kind = Region;
        site.queue = {};
        site.queueIndex = {};
        site.destination = {};
        site.source = {};
        site.secondarySource = {};
        site.thirdSource = {};
      }
      // A generic field-mask consumer must not leak unrequested values even
      // when the wide physical record reserves space for them.
      auto requested = [&](StringRef name) {
        return llvm::any_of(*fields, [&](const llvm::json::Value &value) {
          auto *field = value.getAsObject();
          return field && field->getString("name") == name;
        });
      };
      if (!requested("queue_address"))
        site.queue = {};
      if (!requested("queue_index"))
        site.queueIndex = {};
      if (!requested("destination_address"))
        site.destination = {};
      if (!requested("source_address"))
        site.source = {};
      if (!requested("secondary_source_address"))
        site.secondarySource = {};
      if (!requested("third_source_address"))
        site.thirdSource = {};
      site.phase = true;
      sites.push_back(site);
    }
  } else {
    collectSites(function, maxRegions, sites, unknown, unselectedRegions,
                 selectedRegions);
    if (sites.empty() || sites.size() > 512)
      return error("GCU legacy recorder site budget exceeded");
    legacySiteCount = sites.size();
    for (Site &site : sites)
      site.legacyId = site.id;
    if (includePhaseContext)
      addPhaseContexts(function, maxRegions, sites, unknown, unselectedRegions,
                       selectedRegions, originalIndices);
    if (sites.size() > 512)
      return error("GCU context site budget exceeded");
    primitiveSites.assign(sites.begin(), sites.end());
    if (detailLevel == 1) {
      auto grouped = phaseSites(primitiveSites, originalIndices);
      sites.clear();
      sites.append(grouped.begin(), grouped.end());
    }
  }
  llvm::json::Array staticSites;
  uint32_t staticWork = 0;
  uint64_t staticBytes = 0;
  for (const Site &site : primitiveSites) {
    uint32_t parent = detailLevel == 2 ? site.id : 0;
    for (const Site &stage : sites) {
      if (!stage.phase)
        continue;
      uint32_t first = originalIndices.lookup(stage.op);
      uint32_t last = originalIndices.lookup(stage.end);
      uint32_t member = originalIndices.lookup(site.op);
      if (first <= member && member <= last) {
        parent = stage.id;
        break;
      }
    }
    std::string commonDisposition;
    if (parsedPlan) {
      parent = 0;
      if (auto *coverage = parsedPlan->getAsObject()->getArray("coverage"))
        for (auto &value : *coverage) {
          auto *row = value.getAsObject();
          if (row && row->getInteger("site_id") == site.id) {
            if (auto event = row->getInteger("event_id"))
              parent = *event;
            if (auto disposition = row->getString("disposition"))
              commonDisposition = disposition->str();
          }
        }
    }
    staticSites.push_back(llvm::json::Object{
        {"id", site.id},
        {"kind", static_cast<uint32_t>(site.kind)},
        {"dynamic_site_id", parent},
        {"site_role",
         site.context ? "added_phase_context" : "legacy_execution_site"},
        {"legacy_site_id", site.legacyId},
        {"coverage", parsedPlan ? commonDisposition
                     : parent   ? (detailLevel == 1 ? "summarized_in_phase"
                                                    : "individual_endpoints")
                                : "unobserved"},
        {"operation", site.op->getName().getStringRef().str()},
        {"location", printed(site.op->getLoc())},
        {"source_membership",
         sourceMembership(site, originalIndices, staticWork, staticBytes)}});
  }
  llvm::json::Array operationInventory;
  uint32_t inventoryCount = 0, unobservedMain = 0;
  uint64_t inventoryBytes = 0;
  bool inventoryExceeded = false;
  if (includePhaseContext)
    function.walk([&](Operation *op) {
      if (++inventoryCount > 20000)
        return;
      uint32_t ordinal = originalIndices.lookup(op);
      llvm::json::Array observedBy;
      for (const Site &site : sites) {
        uint32_t first = originalIndices.lookup(site.op);
        uint32_t last = originalIndices.lookup(site.end ? site.end : site.op);
        if (first <= ordinal && ordinal <= last)
          observedBy.push_back(site.id);
      }
      bool main = sourceMath(op) || nativeExecution(op) ||
                  contextBorderClass(op) || classify(op, 0).has_value();
      if (main && observedBy.empty())
        ++unobservedMain;
      auto source = op->getAttrOfType<IntegerAttr>("flagtree.debug.op_id");
      auto coordinate = op->getLoc()->findInstanceOf<FileLineColLoc>();
      inventoryBytes +=
          192 + op->getName().getStringRef().size() + observedBy.size() * 12 +
          (coordinate ? coordinate.getFilename().getValue().size() : 0);
      if (inventoryBytes > 4 * 1024 * 1024) {
        inventoryExceeded = true;
        return;
      }
      llvm::json::Object row{
          {"operation_index", ordinal},
          {"parent_operation_index",
           op == function.getOperation()
               ? int64_t(-1)
               : int64_t(originalIndices.lookup(op->getParentOp()))},
          {"operation", op->getName().getStringRef().str()},
          {"source_op_id", source && !source.getValue().isNegative() &&
                                   source.getValue().getActiveBits() <= 31
                               ? source.getInt()
                               : 0},
          {"main_execution_candidate", main},
          {"coverage",
           observedBy.empty() ? "unobserved" : "planned_observer_membership"},
          {"observed_by", std::move(observedBy)}};
      if (auto enter = op->getAttrOfType<StringAttr>("enter"))
        row["enter"] = enter.getValue().str();
      if (coordinate) {
        row["file"] = coordinate.getFilename().getValue().str();
        row["line"] = coordinate.getLine();
        row["column"] = coordinate.getColumn();
      }
      operationInventory.push_back(std::move(row));
    });
  if (inventoryCount > 20000 || inventoryExceeded)
    return error("GCU full operation inventory exceeds budget");
  Location loc = function.getLoc();
  uint32_t privateCapacity = privateRecordCapacity(function, sites, capacity);
  uint32_t recordWords = detailLevel == 1 ? 12 : Words;
  uint32_t headerWords = detailLevel == 1 ? 16 : 8;
  Recorder r{OpBuilder(&context),
             loc,
             {},
             {},
             {},
             {},
             {},
             capacity,
             recordWords,
             headerWords,
             detailLevel == 1};
  r.b.setInsertionPointToStart(&function.front());
  auto localType = MemRefType::get(
      {headerWords + int64_t(privateCapacity) * recordWords}, r.b.getI32Type());
  r.ring = r.b.create<memref::AllocOp>(loc, localType);
  r.cursor =
      r.b.create<memref::AllocOp>(loc, MemRefType::get({1}, r.b.getI32Type()));
  r.b.create<memref::StoreOp>(loc, r.i32(0), r.cursor, ValueRange{r.index(0)});
  auto x = r.b.create<gpu::BlockIdOp>(loc, gpu::Dimension::x);
  auto y = r.b.create<gpu::BlockIdOp>(loc, gpu::Dimension::y);
  auto z = r.b.create<gpu::BlockIdOp>(loc, gpu::Dimension::z);
  auto gx = r.b.create<gpu::GridDimOp>(loc, gpu::Dimension::x);
  auto gy = r.b.create<gpu::GridDimOp>(loc, gpu::Dimension::y);
  auto gz = r.b.create<gpu::GridDimOp>(loc, gpu::Dimension::z);
  Value xy = r.b.create<arith::MulIOp>(loc, gx, gy);
  r.program = r.b.create<arith::AddIOp>(
      loc, x,
      r.b.create<arith::AddIOp>(loc, r.b.create<arith::MulIOp>(loc, y, gx),
                                r.b.create<arith::MulIOp>(loc, z, xy)));
  Value last = r.b.create<arith::SubIOp>(
      loc, r.b.create<arith::MulIOp>(loc, xy, gz), r.index(1));
  Value firstProgram = r.b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                 r.program, r.index(0));
  Value lastProgram =
      r.b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, r.program, last);
  Value actor = r.b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
  Value actorZero = r.b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              actor, r.index(0));
  r.selected = r.b.create<arith::AndIOp>(
      loc, actorZero, r.b.create<arith::OrIOp>(loc, firstProgram, lastProgram));
  // Declarations live beside the func in the same GPU symbol table.
  {
    OpBuilder::InsertionGuard insertion(r.b);
    r.b.setInsertionPoint(function);
    for (auto [name, type] :
         {std::pair<StringRef, Type>{"_ZN4tops12global_timerEv",
                                     r.b.getI64Type()},
          {"flagprism_gcu_clock_identity_v1", r.b.getI32Type()},
          {"flagprism_gcu_clock_low32_v1", r.b.getI32Type()}}) {
      Operation *existing =
          SymbolTable::lookupSymbolIn(function->getParentOp(), name);
      if (existing) {
        auto declaration = dyn_cast<LLVM::LLVMFuncOp>(existing);
        if (!declaration || !declaration.isExternal() ||
            declaration.getFunctionType().isVarArg() ||
            !declaration.getFunctionType().getParams().empty() ||
            declaration.getFunctionType().getReturnType() != type)
          return error("GCU reserved clock declaration has an incompatible "
                       "definition or signature");
      } else
        r.b.create<LLVM::LLVMFuncOp>(loc, name,
                                     LLVM::LLVMFunctionType::get(type, {}));
    }
  }
  SmallVector<Value, 3> anchorBegin;
  if (detailLevel == 1)
    anchorBegin = r.clock(0, false, true);
  uint32_t originWork = 0;
  uint64_t originBytes = 0;
  SmallVector<llvm::json::Object> memberships;
  for (const Site &site : sites)
    memberships.push_back(
        sourceMembership(site, originalIndices, originWork, originBytes));
  size_t sourceIndex = 0;
  llvm::json::Array descriptors;
  for (const Site &site : sites) {
    auto membership = std::move(memberships[sourceIndex++]);
    r.loc = site.op->getLoc();
    r.b.setInsertionPoint(site.op);
    auto begin = r.clock(site.id, false);
    r.b.setInsertionPointAfter(site.end ? site.end : site.op);
    auto end = r.clock(site.id, true);
    r.record(site, begin[0], begin[1], begin[2], end[0], end[1], end[2]);
    llvm::json::Array parentContexts;
    if (includePhaseContext && detailLevel == 2) {
      uint32_t first = originalIndices.lookup(site.op);
      uint32_t last = originalIndices.lookup(site.end ? site.end : site.op);
      for (const Site &parent : sites) {
        if (!parent.context || !parent.end || parent.id == site.id)
          continue;
        uint32_t outerFirst = originalIndices.lookup(parent.op);
        uint32_t outerLast = originalIndices.lookup(parent.end);
        if (outerFirst <= first && last <= outerLast &&
            (outerFirst < first || last < outerLast))
          parentContexts.push_back(parent.id);
      }
    }
    descriptors.push_back(llvm::json::Object{
        {"context_parent_site_ids", std::move(parentContexts)},
        {"id", site.id},
        {"operation", site.op->getName().getStringRef().str()},
        {"kind", static_cast<uint32_t>(site.kind)},
        {"location", printed(site.op->getLoc())},
        {"source_membership", std::move(membership)},
        {"record_words", recordWords},
        {"header_words", headerWords},
        {"clock_encoding",
         detailLevel == 1 ? "low32_anchored_v1" : "full64_v1"},
        {"phase_class", site.phaseClass},
        {"site_role", detailLevel == 1 ? "overview_phase"
                      : site.context   ? "added_phase_context"
                                       : "legacy_execution_site"},
        {"context_role", !site.context ? ""
                         : contextBorderClass(site.op)
                             ? "paired_compute_container"
                         : nativeExecution(site.op) ? "native_compute"
                                                    : "source_math"},
        {"legacy_site_id", site.legacyId},
        {"phase_name", (!site.phase && !site.context) ? ""
                       : site.phaseClass == 1         ? "transfer submit/wait"
                       : site.phaseClass == 2         ? "matrix compute"
                       : site.phaseClass == 3         ? "source compute"
                       : site.phaseClass == 5         ? "reduction"
                       : site.phaseClass == 6         ? "scan"
                       : site.phaseClass == 7         ? "histogram"
                       : site.phaseClass == 8         ? "native compute"
                                                      : "barrier"},
        {"native_clock_marker",
         llvm::json::Object{{"file", "__flagprism_gcu_clock_v1__"},
                            {"line", site.id},
                            {"begin_column", 1},
                            {"end_column", 2},
                            {"begin_identity_column", 3},
                            {"end_identity_column", 4}}},
        {"buffer_operand_count",
         site.kind == Compute ? site.op->getNumOperands() : 0},
        {"captured_compute_buffer_operands",
         site.kind == Compute ? std::min<unsigned>(4, site.op->getNumOperands())
                              : 0},
        {"engine_busy_verified", false},
        {"source_cost_verified", false}});
  }
  if (parsedPlan) {
    auto *events = parsedPlan->getAsObject()->getArray("events");
    for (auto [index, value] : llvm::enumerate(*events)) {
      auto *descriptor = descriptors[index].getAsObject();
      auto *event = value.getAsObject();
      descriptor->insert({"common_event", llvm::json::Object(*event)});
      (*descriptor)["phase_name"] = event->getString("role")->str();
      (*descriptor)["site_role"] = "common_planned_event";
    }
  }
  SmallVector<func::ReturnOp> returns;
  function.walk([&](func::ReturnOp op) { returns.push_back(op); });
  for (auto ret : returns) {
    r.loc = ret.getLoc();
    r.b.setInsertionPoint(ret);
    SmallVector<Value, 3> anchorEnd;
    if (detailLevel == 1)
      anchorEnd = r.clock(0, true, true);
    auto publish = r.b.create<scf::IfOp>(r.loc, r.selected, false);
    OpBuilder::InsertionGuard insertion(r.b);
    r.b.setInsertionPointToStart(publish.thenBlock());
    Value attempted =
        r.b.create<memref::LoadOp>(r.loc, r.cursor, ValueRange{r.index(0)});
    Value saturated = r.b.create<arith::CmpIOp>(r.loc, arith::CmpIPredicate::eq,
                                                attempted, r.i32(0x7fffffff));
    Value flags =
        r.b.create<arith::SelectOp>(r.loc, saturated, r.i32(0x30), r.i32(0x20));
    Value written =
        r.b.create<arith::MinUIOp>(r.loc, attempted, r.i32(capacity));
    Value dropped = r.b.create<arith::SubIOp>(r.loc, attempted, written);
    // Every retained word is assigned before this single post-user publication.
    // The runtime zero-initializes the complete destination allocation on the
    // launch stream. Publish only initialized header/record bytes: clearing the
    // unused private capacity here needlessly adds capacity-sized scalar work
    // to every selected program and copies bytes that already have value zero.
    // Keep the full slot stride/header ABI so observers and overflow decoding
    // remain unchanged; untouched destination tails retain their initialized 0.
    Value publicationWords = r.b.create<arith::AddIOp>(
        r.loc,
        r.b.create<arith::MulIOp>(
            r.loc,
            r.b.create<arith::IndexCastOp>(r.loc, r.b.getIndexType(), written),
            r.index(recordWords)),
        r.index(headerWords));
    SmallVector<Value> header{
        written,
        r.i32(capacity),
        dropped,
        flags,
        r.i32(recordWords * 4),
        r.i32(headerWords * 4 + capacity * recordWords * 4),
        attempted,
        r.as32(r.program)};
    if (detailLevel == 1)
      header.append({anchorBegin[0], anchorBegin[1], anchorEnd[0], anchorEnd[1],
                     anchorBegin[2], anchorEnd[2], r.i32(SealLow),
                     r.i32(SealHigh)});
    for (unsigned i = 0; i < header.size(); ++i)
      r.store(r.index(i), header[i]);
    Value slot = r.b.create<arith::SelectOp>(
        r.loc, firstProgram, r.index(0),
        r.index(headerWords + capacity * recordWords));
    OperationState conversion(r.loc, "gcu.ptr2memref");
    conversion.addOperands(function.getArgument(hiddenArgument));
    conversion.addTypes(
        MemRefType::get({ShapedType::kDynamic}, r.b.getI32Type()));
    Value output = r.b.create(conversion)->getResult(0);
    auto tag = r.b.create<memref::AllocOp>(
        r.loc, MemRefType::get({1}, r.b.getI32Type()));
    tag->setAttr("gcu_private_tag", r.b.getUnitAttr());
    r.b.create<memref::DmaStartOp>(r.loc, r.ring, ValueRange{r.index(0)},
                                   output, ValueRange{slot}, publicationWords,
                                   tag, ValueRange{r.index(0)});
    r.b.create<memref::DmaWaitOp>(r.loc, tag, ValueRange{r.index(0)},
                                  publicationWords);
    r.b.create<memref::DeallocOp>(r.loc, tag);
  }
  for (auto ret : returns) {
    r.b.setInsertionPoint(ret);
    r.b.create<memref::DeallocOp>(ret.getLoc(), r.cursor);
    r.b.create<memref::DeallocOp>(ret.getLoc(), r.ring);
  }
  if (failed(verify(*module)))
    return error("GCU execution recorder generated invalid IR");
  GcuExecutionRewrite result;
  llvm::raw_string_ostream stream(result.ir);
  module->print(stream,
                OpPrintingFlags().printGenericOpForm().enableDebugInfo());
  stream.flush();
  auto checked = checkGcuObserverTransformation(
      *originalModule, *module, originalOperations, hiddenArgument);
  if (!checked)
    return checked.takeError();
  auto preservation = llvm::json::parse(*checked);
  if (!preservation)
    return preservation.takeError();
  llvm::json::Object manifest{
      {"schema_version", 1},
      {"record_layout", detailLevel == 1 ? "gcu_execution_phase_v5"
                                         : "gcu_execution_timeline_v3"},
      {"hidden_argument_index", hiddenArgument},
      {"record_size", recordWords * 4},
      {"detail_level", detailLevel},
      {"include_phase_context", includePhaseContext},
      {"legacy_site_count", legacySiteCount},
      {"operation_inventory_status", includePhaseContext
                                         ? "complete_original_function_index"
                                         : "not_requested_legacy_path"},
      {"unobserved_main_execution_candidates",
       includePhaseContext ? int64_t(unobservedMain) : int64_t(-1)},
      {"operation_inventory", std::move(operationInventory)},
      {"operation_inventory_semantics",
       "planned_static_membership_not_branch_execution_or_exclusive_cost"},
      {"record_publication_order",
       "completed_pairs_append_order_not_timestamp_order"},
      {"phase_policy", detailLevel == 1 ? "straight_line_primitive_class_v1"
                                        : "individual_execution_sites_v1"},
      {"static_execution_sites", std::move(staticSites)},
      {"buffer_arguments_version", 2},
      {"buffer_address_encoding", detailLevel == 1
                                      ? "static_phase_membership_only"
                                      : "gcu_ptr2int_i64_v1"},
      {"queue_address_encoding", "sdk_private_tag_index"},
      {"selected_source_regions", selectedRegions},
      {"unselected_source_regions", std::move(unselectedRegions)},
      {"capacity", capacity},
      {"header_size", headerWords * 4},
      {"clock_encoding", detailLevel == 1 ? "low32_anchored_v1" : "full64_v1"},
      {"slot_bytes", headerWords * 4 + capacity * recordWords * 4},
      {"observer", "work_item_0_first_last_program"},
      {"publication",
       "local_scalar_records_then_private_tag_DMA_at_original_return"},
      {"publication_extent", "header_and_written_records_v1"},
      {"private_record_capacity", privateCapacity},
      {"user_program_preservation", std::move(*preservation)},
      {"sites", std::move(descriptors)},
      {"unobserved_primitives", std::move(unknown)},
      {"physical_epoch_verified", false},
      {"engine_busy_verified", false}};
  if (parsedPlan) {
    manifest["observation_plan"] = std::move(*parsedPlan);
    manifest["phase_policy"] = "common_observation_plan_v1";
    manifest["recorder_selection"] = "requested_payload_fields";
  }
  result.manifest =
      llvm::formatv("{0:2}", llvm::json::Value(std::move(manifest))).str();
  return result;
}
} // namespace mlir::flagtree::debugger
