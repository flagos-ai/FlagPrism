#include "Analysis/ScopeIdAllocation.h"
#include "Conversion/ProtonToProtonGPU/Passes.h"
#include "Dialect/Proton/IR/Dialect.h"
#include "Dialect/ProtonGPU/IR/Dialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <utility>

namespace mlir {
namespace triton {
namespace proton {

#define GEN_PASS_DEF_CONVERTPROTONTOPROTONGPU
#include "Conversion/ProtonToProtonGPU/Passes.h.inc"

#define DEBUG_TYPE "proton-to-proton-gpu"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

constexpr float maxSharedMemRatio = 0.04; // 4 percent of max shared mem

namespace {

void parseSelectIds(llvm::StringRef selectIds,
                    llvm::SmallVectorImpl<int32_t> &selectIdVec) {
  auto rest = selectIds;
  while (!rest.empty()) {
    llvm::StringRef id;
    std::tie(id, rest) = rest.split(',');
    if (id.trim().size() > 0) {
      selectIdVec.push_back(std::stoi(id.str()));
    }
    if (rest.trim().size() == 0)
      break;
  }
  llvm::sort(selectIdVec);
  selectIdVec.erase(std::unique(selectIdVec.begin(), selectIdVec.end()),
                    selectIdVec.end());
}

template <typename T, typename OP> bool hasOperator(T *o) {
  bool exist = false;
  o->walk([&](OP op) {
    exist = true;
    return WalkResult::interrupt();
  });
  return exist;
}

template <typename Encoding>
using CGALayout = decltype(std::declval<Encoding>().getCGALayout());

template <typename Layout>
using FromSplitParams = decltype(Layout::fromSplitParams(
    std::declval<MLIRContext *>(), {1}, {1}, {0}));

// Vendor dialects can expose different layout APIs within one FlagTree release.
template <typename Encoding>
auto makeCTALayout(MLIRContext *context, ArrayRef<unsigned> ctasPerCGA,
                   ArrayRef<unsigned> ctaSplitNum,
                   ArrayRef<unsigned> ctaOrder) {
  if constexpr (llvm::is_detected<CGALayout, Encoding>::value) {
    return CGALayout<Encoding>::fromSplitParams(context, ctasPerCGA,
                                                ctaSplitNum, ctaOrder);
  } else {
    using Layout = decltype(std::declval<Encoding>().getCTALayout());
    if constexpr (llvm::is_detected<FromSplitParams, Layout>::value)
      return Layout::fromSplitParams(context, ctasPerCGA, ctaSplitNum,
                                     ctaOrder);
    else
      return Layout::get(context, ctasPerCGA, ctaSplitNum, ctaOrder);
  }
}

template <typename Op>
using ExplicitCaptures =
    decltype(std::declval<Op>().getExplicitCapturesMutable());

// The explicit captures moved from warp_specialize to its partitions op.
template <typename WarpOp> Operation *getCaptureOwner(WarpOp &op) {
  if constexpr (llvm::is_detected<ExplicitCaptures, WarpOp>::value)
    return op.getOperation();
  else
    return op.getPartitionOp().getOperation();
}

void instrumentWarpSpecializeOps(FuncOp func, Value buffer, Value profileMem) {
  for (auto wsOp : func.getOps<triton::gpu::WarpSpecializeOp>()) {
    auto loc = wsOp.getLoc();
    if (hasOperator<Operation, proton::RecordOp>(wsOp.getOperation())) {
      Operation *owner = getCaptureOwner(wsOp);
      owner->insertOperands(owner->getNumOperands(), {buffer, profileMem});
      for (Region *region : wsOp.getPartitionRegions()) {
        region->addArgument(buffer.getType(), loc);
        region->addArgument(profileMem.getType(), loc);
      }
    }
  }
}

// Register-like values can be forwarded without changing their bits or layout.
// Tokens/memdescs are deliberately not reinterpreted as ordinary values. Their
// issue/wait semantics still require separate final-object/participant
// evidence.
static bool supportsBoundaryValue(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  return isa<IntegerType, FloatType, triton::PointerType>(type);
}

LogicalResult replaceProtonRecordOp(OpBuilder &builder, FuncOp func,
                                    Value segment, MetricType metricType,
                                    ModuleScopeIdAllocation &scopeInfo,
                                    bool clockExtension) {
  mlir::IntegerType clkType =
      clockExtension ? mlir::IntegerType::get(builder.getContext(), 64)
                     : mlir::IntegerType::get(builder.getContext(), 32);

  llvm::DenseMap<StringAttr, Operation *> observed;
  auto module = func->getParentOfType<ModuleOp>();
  if (module->hasAttr("proton.timeline_boundary_version"))
    func.walk([&](Operation *op) {
      if (auto name = op->getAttrOfType<StringAttr>("proton.timeline_scope"))
        observed[name] = op;
    });
  auto readCounter = [&](proton::RecordOp record) -> Value {
    SmallVector<Value> dependencies;
    Operation *operation = observed.lookup(record.getNameAttr());
    if (operation) {
      ValueRange values = record.getIsStart()
                              ? ValueRange(operation->getOperands())
                              : ValueRange(operation->getResults());
      for (Value value : values)
        if (supportsBoundaryValue(value.getType()))
          dependencies.push_back(value);
    }
    auto read = builder.create<gpu::ReadCounterOp>(record.getLoc(), clkType,
                                                   metricType, dependencies);
    if (module->hasAttr("proton.timeline_marker_version")) {
      read->setAttr("proton.timeline_site_id",
                    builder.getI32IntegerAttr(scopeInfo.getOpScopeId(record)));
      read->setAttr("proton.timeline_is_start",
                    builder.getBoolAttr(record.getIsStart()));
    }
    Value counter = read;
    if (operation && record.getIsStart())
      for (OpOperand &operand : operation->getOpOperands())
        if (supportsBoundaryValue(operand.get().getType())) {
          Value forwarded = builder.create<gpu::BoundaryAnchorOp>(
              record.getLoc(), operand.get().getType(), counter, operand.get());
          operand.set(forwarded);
        }
    return counter;
  };
  auto association = [&](proton::RecordOp record) -> Value {
    auto version =
        module->getAttrOfType<IntegerAttr>("proton.timeline_record_version");
    if (!version || version.getInt() != 3)
      return {};
    auto *operation = observed.lookup(record.getNameAttr());
    if (!operation)
      return {};
    auto name = operation->getName().getStringRef();
    if (name == "ttg.async_copy_global_to_local")
      return operation->getOperand(1);
    if (name == "ttg.local_load")
      return operation->getOperand(0);
    return {};
  };

  // Replace all proton::RecordOp in the worker warps.
  func->walk([&](triton::gpu::WarpSpecializePartitionsOp partitions) {
    auto loc = partitions.getLoc();
    for (auto &partition : partitions.getPartitionRegions()) {
      if (hasOperator<Region, proton::RecordOp>(&partition)) {
        Block &block = partition.front();
        builder.setInsertionPointToStart(&block);
        int argNum = block.getNumArguments();
        auto bufferArg = block.getArgument(argNum - 2);
        auto profileMemArg = block.getArgument(argNum - 1);

        // Create a new segment for the worker warp.
        Value newSegment = builder.create<gpu::SegmentAllocOp>(
            loc, segment.getType(), bufferArg);

        // Restore warp-level context before profiling.
        builder.create<gpu::RestoreCtxOp>(loc, newSegment, profileMemArg);

        // Replace all proton::RecordOp.
        partition.walk([&](proton::RecordOp record) {
          builder.setInsertionPoint(record);

          Value counter = readCounter(record);
          int scopeId = scopeInfo.getOpScopeId(record);
          builder.create<gpu::CircularStoreOp>(loc, newSegment, counter,
                                               record.getIsStart(), scopeId,
                                               association(record));
          record.erase();
        });

        // Save warp-level context after profiling.
        partition.walk([&](triton::gpu::WarpReturnOp ret) {
          builder.setInsertionPoint(ret);
          builder.create<gpu::SaveCtxOp>(loc, newSegment, profileMemArg);
        });
      }
    }
  });

  // Replace all proton::RecordOp in the master warps. For the master warps, we
  // don't need to restore warp-level context and we save the context in the end
  // of kernel (right before FinalizeOp).
  auto loc = func.getLoc();
  func->walk([&](proton::RecordOp record) {
    builder.setInsertionPoint(record);
    Value counter = readCounter(record);
    int scopeId = scopeInfo.getOpScopeId(record);
    builder.create<gpu::CircularStoreOp>(loc, segment, counter,
                                         record.getIsStart(), scopeId,
                                         association(record));
    record.erase();
  });

  return success();
}

int getAllocSharedMemSize(int maxSharedMemSize, int sharedMemUsed,
                          int segmentNum, int bytesPerEntry) {
  const int wordsPerEntry = bytesPerEntry / 4; // 1 word = 4 bytes
  const int circularHeaderSize = gpu::getCircularHeaderSize(); // byte size
  sharedMemUsed = llvm::alignTo(sharedMemUsed, bytesPerEntry);
  if (sharedMemUsed >= maxSharedMemSize) {
    // We just assume there's enough shared memory and error out if not during
    // execution.
    maxSharedMemSize += sharedMemUsed;
  }

  int segmentByteSizeShared =
      llvm::NextPowerOf2((maxSharedMemSize - sharedMemUsed) / segmentNum) / 2;
  int numSharedEntries = segmentByteSizeShared * segmentNum / bytesPerEntry;
  int allocSharedMemSize = numSharedEntries * bytesPerEntry;

  int estimatedOccupany = maxSharedMemSize / std::max(1, sharedMemUsed);
  if (estimatedOccupany <= 1)
    return allocSharedMemSize;

  int maxAllocSharedMemSize = maxSharedMemSize * maxSharedMemRatio;
  while (allocSharedMemSize > maxAllocSharedMemSize)
    allocSharedMemSize /= 2;

  return allocSharedMemSize;
}
} // namespace

class ConvertProtonToProtonGPUPass
    : public impl::ConvertProtonToProtonGPUBase<ConvertProtonToProtonGPUPass> {
public:
  ConvertProtonToProtonGPUPass(
      MetricType metricType, SamplingStrategy samplingStrategy,
      llvm::StringRef samplingOptions, gpu::Granularity granularity,
      gpu::BufferStrategy bufferStrategy, gpu::BufferType bufferType,
      int32_t bufferSize, int32_t maxSharedMemSize, int64_t profileScratchSize,
      int32_t profileScratchAlignment, bool clockExtension)
      : ConvertProtonToProtonGPUBase<ConvertProtonToProtonGPUPass>() {
    this->metricType = metricType;
    this->samplingStrategy = samplingStrategy;
    this->granularity = granularity;
    this->samplingOptions = samplingOptions.str();
    this->bufferStrategy = bufferStrategy;
    this->bufferType = bufferType;
    this->bufferSize = bufferSize;
    this->maxSharedMemSize = maxSharedMemSize;
    this->profileScratchSize = profileScratchSize;
    this->profileScratchAlignment = profileScratchAlignment;
    this->clockExtension = clockExtension;
  }

  LogicalResult circularRecordStrategyLowering(FuncOp func) {
    MLIRContext *context = func.getContext();
    Location loc = func->getLoc();
    ModuleOp mod = llvm::cast<ModuleOp>(func->getParentOp());

    OpBuilder builder(context);
    builder.setInsertionPointToStart(&func.getBody().front());

    int numWarps = gpu::getTotalNumWarps(mod);

    llvm::SmallVector<int32_t, 8> selectIdVec;
    int segmentNum = numWarps;
    if (!samplingOptions.empty() &&
        samplingStrategy == SamplingStrategy::SELECTIVE) {
      parseSelectIds(samplingOptions, selectIdVec);
      segmentNum = selectIdVec.size();
      if (segmentNum && granularity != gpu::Granularity::WARP) {
        mlir::emitError(
            loc, "only warp granularity supports selective ids for now.");
        return failure();
      }
    }

    int sharedMemUsed = 0;
    if (mod->hasAttr("ttg.shared"))
      sharedMemUsed =
          mod->getAttrOfType<mlir::IntegerAttr>("ttg.shared").getInt();

    const int bytesPerEntry = gpu::getBytesPerClockEntry(mod);
    int allocSharedMemSize = getAllocSharedMemSize(
        maxSharedMemSize, sharedMemUsed, segmentNum, bytesPerEntry);

    if (bufferSize != 0)
      bufferSize = llvm::alignTo(bufferSize, bytesPerEntry);
    if (bufferSize != 0 && bufferSize / segmentNum < bytesPerEntry) {
      mlir::emitError(
          loc, "profile buffer cannot hold one complete entry per segment");
      return failure();
    }
    // Validate buffer size
    if (bufferSize != 0 && !llvm::isPowerOf2_32(bufferSize / segmentNum)) {
      mlir::emitError(loc, "buffer-size per segment(" +
                               llvm::Twine(segmentNum) +
                               ") must be power of 2");
      return failure();
    }

    int allocBufferSize;
    if (bufferType == gpu::BufferType::SHARED) {
      if (mod->hasAttr("proton.timeline_record_version") && bufferSize > 0) {
        // The timeline planner admits an explicit capacity. Legacy occupancy
        // heuristics must not silently shrink that capacity and lose events.
        int alignedShared = llvm::alignTo(sharedMemUsed, bytesPerEntry);
        if (alignedShared >= maxSharedMemSize ||
            bufferSize > maxSharedMemSize - alignedShared) {
          mlir::emitError(
              loc, "explicit timeline buffer exceeds target shared memory");
          return failure();
        }
        allocBufferSize = bufferSize;
      } else if (bufferSize > 0) {
        allocBufferSize = std::min(allocSharedMemSize, bufferSize.getValue());
      } else {
        allocBufferSize = allocSharedMemSize;
      }
    } else if (bufferType == gpu::BufferType::GLOBAL) {
      allocBufferSize = bufferSize;
    } else {
      mlir::emitError(loc, "buffer-type not supported");
      return failure();
    }

    if (allocBufferSize <= 0) {
      mlir::emitError(loc, "profiling buffer size should be greater than 0");
      return failure();
    }

    // Circular strategy memory layout (total: allocProfileScratchSize bytes)
    //  +-----------------------------------------------+
    //  | header (circularHeaderSize bytes)             |
    //  +-----------------------------------------------+
    //  | contexts for all warps (4 bytes x numWarps)   |
    //  +-----------------------------------------------+
    //  | profiled data (allocBufferSize bytes)         |
    //  +-----------------------------------------------+
    const int circularHeaderSize = gpu::getCircularHeaderSize(); // byte size

    int allocProfileScratchSize =
        llvm::alignTo(allocBufferSize + circularHeaderSize + numWarps * 4,
                      profileScratchAlignment);

    if (profileScratchSize < allocProfileScratchSize) {
      LDBG("Global scratch memory for proton profiling is not large "
           "enough, we allocate the scratch size as " +
           llvm::Twine(allocProfileScratchSize) + " bytes.");
    }

    Value buffer;
    llvm::SmallVector<unsigned, 1> ctasPerCGA{1};
    llvm::SmallVector<unsigned, 1> ctaSplitNum{1};
    llvm::SmallVector<unsigned, 1> ctaOrder{0};
    using SharedEncoding = triton::gpu::SwizzledSharedEncodingAttr;
    auto ctaLayout = makeCTALayout<SharedEncoding>(context, ctasPerCGA,
                                                   ctaSplitNum, ctaOrder);
    auto encoding = SharedEncoding::get(context, 1, 1, 1, {0}, ctaLayout);

    if (bufferType == gpu::BufferType::SHARED) {
      Attribute sharedMemorySpace =
          triton::gpu::SharedMemorySpaceAttr::get(context);
      auto sharedBufferType = triton::gpu::MemDescType::get(
          {allocBufferSize / 4}, builder.getI32Type(), encoding,
          sharedMemorySpace, /*mutable_memory=*/true);
      buffer = builder.create<triton::gpu::LocalAllocOp>(loc, sharedBufferType);
    } else if (bufferType == gpu::BufferType::GLOBAL) {
      mlir::emitError(loc, "not implemented yet");
      return failure();
    } else {
      mlir::emitError(loc, "buffer-type not supported");
      return failure();
    }

    auto memorySpace =
        mlir::cast<triton::gpu::MemDescType>(buffer.getType()).getMemorySpace();
    auto segmentType = gpu::SegmentType::get(
        context, allocBufferSize, memorySpace, granularity, selectIdVec);
    Value segment =
        builder.create<gpu::SegmentAllocOp>(loc, segmentType, buffer);

    ModuleScopeIdAllocation &scopeInfo = getAnalysis<ModuleScopeIdAllocation>();

    // Set insertion point to the start of the function
    builder.setInsertionPointToStart(&func.getBody().front());

    Value profileMem = builder.create<gpu::GlobalScratchAllocOp>(
        loc, triton::getPointerType(builder.getI32Type()),
        allocProfileScratchSize, profileScratchAlignment);

    if (hasOperator<Operation, triton::gpu::WarpSpecializeOp>(
            func.getOperation()))
      builder.create<gpu::InitCtxOp>(loc, profileMem);

    instrumentWarpSpecializeOps(func, buffer, profileMem);

    if (failed(replaceProtonRecordOp(builder, func, segment, metricType,
                                     scopeInfo, clockExtension)))
      return failure();

    func.walk([&](triton::ReturnOp ret) {
      builder.setInsertionPoint(ret);
      // Timeline v2 copies each observer's own shared segment. Do not add a
      // CTA completion barrier to the original program for logging purposes.
      if (!mod->hasAttr("proton.timeline_record_version"))
        builder.create<mlir::gpu::BarrierOp>(loc);
      builder.create<gpu::FinalizeOp>(loc, segment, profileMem);
    });

    return success();
  }

  LogicalResult censusRecordStrategyLowering(FuncOp func) {
    auto &scopeInfo = getAnalysis<ModuleScopeIdAllocation>();
    auto names = scopeInfo.getScopeIdNames();
    if (names.empty())
      return func.emitError("source census has no compiler observation sites");
    unsigned slots = 0;
    for (auto &entry : names)
      slots = std::max(slots, unsigned(entry.first + 1));
    if (slots > 128)
      return func.emitError("source census site count exceeds compiler bound");
    OpBuilder builder(func.getContext());
    builder.setInsertionPointToStart(&func.getBody().front());
    unsigned actors = 1;
    func.walk([&](proton::RecordOp record) {
      if (auto actor =
              record->getAttrOfType<IntegerAttr>("proton.census_actor"))
        actors = std::max(actors, unsigned(actor.getInt() + 1));
    });
    const unsigned stride =
        llvm::alignTo(slots * actors * 8u, unsigned(profileScratchAlignment));
    auto scratch = builder.create<gpu::GlobalScratchAllocOp>(
        func.getLoc(), triton::getPointerType(builder.getI32Type()),
        int32_t(stride), int32_t(profileScratchAlignment.getValue()));
    llvm::DenseMap<Region *, Value> partitionScratch;
    func.walk<WalkOrder::PreOrder>([&](triton::gpu::WarpSpecializeOp ws) {
      Value capturedScratch = scratch;
      if (auto enclosing =
              ws->getParentOfType<triton::gpu::WarpSpecializePartitionsOp>()) {
        Operation *child = ws;
        while (child->getParentOp() != enclosing.getOperation())
          child = child->getParentOp();
        capturedScratch = partitionScratch.lookup(child->getParentRegion());
      }
      Operation *owner = getCaptureOwner(ws);
      owner->insertOperands(owner->getNumOperands(), {capturedScratch});
      for (Region *region : ws.getPartitionRegions())
        partitionScratch[region] =
            region->addArgument(scratch.getType(), ws.getLoc());
    });
    SmallVector<proton::RecordOp> records;
    func.walk([&](proton::RecordOp record) { records.push_back(record); });
    for (auto record : records) {
      if (record.getIsStart()) {
        builder.setInsertionPoint(record);
        Value localScratch = scratch;
        if (auto partitions = record->getParentOfType<
                              triton::gpu::WarpSpecializePartitionsOp>()) {
          Operation *child = record;
          while (child->getParentOp() != partitions.getOperation())
            child = child->getParentOp();
          localScratch = partitionScratch.lookup(child->getParentRegion());
        }
        auto store = builder.create<gpu::CensusStoreOp>(
            record.getLoc(), localScratch,
            builder.getI32IntegerAttr(scopeInfo.getOpScopeId(record)));
        auto actor = record->getAttrOfType<IntegerAttr>("proton.census_actor");
        auto threads = record->getAttrOfType<IntegerAttr>(
            "proton.census_observer_threads");
        store->setAttr(
            "census_actor_word_offset",
            builder.getI32IntegerAttr(actor ? actor.getInt() * slots * 2 : 0));
        store->setAttr(
            "census_observer_threads",
            builder.getI32IntegerAttr(threads ? threads.getInt() : 0));
      }
      record.erase();
    }
    return success();
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    Location loc = m->getLoc();

    if (m->hasAttr("proton.timeline_marker_version")) {
      auto marker =
          m->getAttrOfType<IntegerAttr>("proton.timeline_marker_version");
      auto boundary =
          m->getAttrOfType<IntegerAttr>("proton.timeline_boundary_version");
      if (!marker || !marker.getType().isInteger(32) || marker.getInt() != 1 ||
          !boundary || !boundary.getType().isInteger(32) ||
          (boundary.getInt() != 2 && boundary.getInt() != 3)) {
        m.emitError(
            "Unsupported timeline marker version or missing boundary ABI");
        return signalPassFailure();
      }
    }

    if (m->hasAttr("proton.timeline_boundary_version")) {
      auto boundary =
          m->getAttrOfType<IntegerAttr>("proton.timeline_boundary_version");
      auto timer = m->getAttrOfType<StringAttr>("proton.timeline_timer");
      if (!boundary || !boundary.getType().isInteger(32) ||
          (boundary.getInt() != 2 && boundary.getInt() != 3) || !timer ||
          timer.getValue() != "nvidia.globaltimer.ns" || !clockExtension) {
        m.emitError("Unsupported timeline compiler boundary version or getter");
        return signalPassFailure();
      }
    }

    if (m->hasAttr("proton.timeline_storage_version")) {
      auto storage =
          m->getAttrOfType<IntegerAttr>("proton.timeline_storage_version");
      auto record =
          m->getAttrOfType<IntegerAttr>("proton.timeline_record_version");
      if (!storage || storage.getInt() != 1 || !record ||
          !record.getType().isInteger(32) ||
          (record.getInt() != 2 && record.getInt() != 3)) {
        m.emitError(
            "Compact timeline storage requires storage v1 and record v2/v3");
        return signalPassFailure();
      }
      if (auto programs =
              m->getAttrOfType<DenseI32ArrayAttr>("proton.selected_programs")) {
        llvm::SmallDenseSet<int32_t, 8> seen;
        for (int32_t program : programs.asArrayRef())
          if (program < 0 || !seen.insert(program).second) {
            m.emitError("Compact timeline program identities must be unique "
                        "and nonnegative");
            return signalPassFailure();
          }
        if (seen.empty()) {
          m.emitError("Compact timeline program selection cannot be empty");
          return signalPassFailure();
        }
      }
    }

    if (m->hasAttr("proton.timeline_record_version")) {
      auto version =
          m->getAttrOfType<IntegerAttr>("proton.timeline_record_version");
      auto timer = m->getAttrOfType<StringAttr>("proton.timeline_timer");
      if (!version || !version.getType().isInteger(32) ||
          (version.getInt() != 2 && version.getInt() != 3) || !timer ||
          timer.getValue() != "nvidia.globaltimer.ns" || !clockExtension ||
          m->hasAttr("proton.source_census")) {
        m.emitError("Timeline records require their matching 64-bit timer and "
                    "interval mode");
        return signalPassFailure();
      }
    }

    // Validate metric type at runtime instead of using assert
    if (metricType != MetricType::CYCLE) {
      mlir::emitError(loc, "only CYCLE metric type is supported currently");
      signalPassFailure();
      return;
    }

    // Check if there are any functions in the module
    int numFuncs = llvm::range_size(m.getOps<triton::FuncOp>());
    if (numFuncs == 0) {
      return; // No functions to process, silently return
    } else if (numFuncs > 1) {
      // We currently only support one function in the module
      mlir::emitError(loc, "only one function per module is supported");
      signalPassFailure();
      return;
    }

    FuncOp func = *m.getOps<triton::FuncOp>().begin();

    if (m->hasAttr("proton.source_census")) {
      if (failed(censusRecordStrategyLowering(func)))
        signalPassFailure();
      return;
    }

    // Check if there are any proton records to process
    if (!hasOperator<Operation, proton::RecordOp>(func.getOperation())) {
      return; // No proton records to process, silently return
    }

    // Validate profile scratch alignment
    if (!llvm::isPowerOf2_32(profileScratchAlignment)) {
      mlir::emitError(loc, "profileScratchAlignment must be power of 2");
      signalPassFailure();
      return;
    }

    // Process based on buffer strategy
    if (bufferStrategy == gpu::BufferStrategy::CIRCULAR) {
      if (failed(circularRecordStrategyLowering(func))) {
        // No need to call signalPassFailure() here as it's already called in
        // circularRecordStrategyLowering
        signalPassFailure();
      }
    } else {
      mlir::emitError(
          loc, "buffer-strategy '" +
                   std::to_string(static_cast<int>(
                       static_cast<gpu::BufferStrategy>(bufferStrategy))) +
                   "' is not supported");
      signalPassFailure();
    }
  }
};

namespace {
class SelectProtonProgramsPass
    : public PassWrapper<SelectProtonProgramsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectProtonProgramsPass)
  explicit SelectProtonProgramsPass(std::vector<int32_t> programs)
      : programs(std::move(programs)) {}
  void runOnOperation() override {
    auto mod = getOperation();
    mod->setAttr("proton.selected_programs",
                 DenseI32ArrayAttr::get(mod.getContext(), programs));
  }

private:
  std::vector<int32_t> programs;
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
createSelectProtonProgramsPass(const std::vector<int32_t> &programs) {
  return std::make_unique<SelectProtonProgramsPass>(programs);
}

std::unique_ptr<OperationPass<ModuleOp>> createConvertProtonToProtonGPUPass(
    MetricType metricType, SamplingStrategy samplingStrategy,
    llvm::StringRef samplingOptions, gpu::Granularity granularity,
    gpu::BufferStrategy bufferStrategy, gpu::BufferType bufferType,
    int32_t bufferSize, int32_t maxSharedMemSize, int64_t profileScratchSize,
    int32_t profileScratchAlignment, bool clkExt) {
  return std::make_unique<ConvertProtonToProtonGPUPass>(
      metricType, samplingStrategy, samplingOptions, granularity,
      bufferStrategy, bufferType, bufferSize, maxSharedMemSize,
      profileScratchSize, profileScratchAlignment, clkExt);
}

} // namespace proton
} // namespace triton
} // namespace mlir
