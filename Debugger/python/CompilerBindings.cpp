#include "Debugger/IR/Dialect.h"
#include "Debugger/Instrumentation/AscendProgramAnchor.h"
#include "Debugger/Instrumentation/Passes.h"
#include "Debugger/Metadata/Passes.h"
#include "ir.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include <cstdint>
#include <iterator>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace py = pybind11;

namespace {

void loadDebuggerDialect(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::flagtree::debugger::FlagTreeDebugDialect>();
  context.appendDialectRegistry(registry);
  context.loadDialect<mlir::flagtree::debugger::FlagTreeDebugDialect>();
}

void validateRecordLevel(int32_t level) {
  if (level != 1 && level != 2)
    throw py::value_error("debugger level must be 1 or 2");
}

} // namespace

void init_flagtree_debugger_compiler(py::module_ &m) {
  m.attr("CONTROL_FLOW_METADATA_VERSION") = 2;
  using namespace mlir;
  using namespace mlir::flagtree::debugger;

  registerFlagTreeDebuggerMetadataPasses();
  registerFlagTreeDebuggerInstrumentationPasses();

  m.def("load_dialects",
        [](MLIRContext &context) { loadDebuggerDialect(context); });
  // Store builders return no Python IR value, so the optional plugin owns the
  // insertion-point lookup instead of extending FlagTree's core IR bindings.
  m.def(
      "annotate_statement_operation",
      [](TritonOpBuilder &builder, const std::string &source,
         py::object resultName, int32_t statementId) {
        auto &opBuilder = builder.getBuilder();
        Block *block = opBuilder.getInsertionBlock();
        auto insertionPoint = opBuilder.getInsertionPoint();
        if (!block || insertionPoint == block->begin())
          throw std::runtime_error(
              "builder has no previously inserted operation");

        Operation &operation = *std::prev(insertionPoint);
        if (!source.empty())
          operation.setAttr("flagtree.debug.triton_statement",
                            opBuilder.getStringAttr(source));
        if (!resultName.is_none())
          operation.setAttr(
              "flagtree.debug.statement_result_name",
              opBuilder.getStringAttr(py::cast<std::string>(resultName)));
        operation.setAttr("flagtree.debug.statement_id",
                          opBuilder.getI32IntegerAttr(statementId));
      },
      py::arg("builder"), py::arg("source"), py::arg("result_name"),
      py::arg("statement_id"));
  m.def("create_debug_collect_begin",
        [](TritonOpBuilder &builder, int32_t level,
           int32_t addrLevel) -> OpState {
          validateRecordLevel(level);
          loadDebuggerDialect(*builder.getContext());
          auto &opBuilder = builder.getBuilder();
          auto addrLevelAttr = addrLevel < 0
                                   ? IntegerAttr()
                                   : opBuilder.getI32IntegerAttr(addrLevel);
          return builder.create<CollectBeginOp>(
              opBuilder.getI32IntegerAttr(level), addrLevelAttr, IntegerAttr());
        });
  m.def("create_debug_collect_end", [](TritonOpBuilder &builder) -> OpState {
    loadDebuggerDialect(*builder.getContext());
    return builder.create<CollectEndOp>(IntegerAttr());
  });
  m.attr("ASCEND_SOURCE_PROGRAM_ANCHOR_VERSION") = 1;
  m.def("prepare_ascend_program_anchors", [](ModuleOp mod) {
    if (auto error = prepareAscendProgramAnchors(mod))
      throw py::value_error(llvm::toString(std::move(error)));
  });
  m.attr("ASCEND_SOURCE_CENSUS_VERSION") = 3;
  m.def("prepare_ascend_source_census_abi",
        [](ModuleOp mod, const std::vector<uint32_t> &selectedSiteIds) {
          auto result = prepareAscendSourceCensusAbi(mod, selectedSiteIds);
          if (!result)
            throw py::value_error(llvm::toString(result.takeError()));
          py::dict abi;
          abi["version"] = 3;
          abi["hidden_argument_index"] = *result;
          abi["site_count"] = selectedSiteIds.size();
          abi["records_per_instance"] = 3 * selectedSiteIds.size();
          abi["record_size"] = 8;
          abi["record_layout"] = "ascend_source_census_v3";
          return abi;
        });
  m.def("prepare_late_observation_abi", [](ModuleOp mod) {
    auto result = prepareLateObservationAbi(mod);
    if (!result)
      throw py::value_error(llvm::toString(result.takeError()));
    return *result;
  });
  m.def("has_debug_collect_markers",
        [](ModuleOp mod) { return hasDebugCollectMarkers(mod); });
  m.def("insert_default_debug_collect_markers", [](ModuleOp mod, int32_t level,
                                                   int32_t addrLevel) {
    validateRecordLevel(level);
    return succeeded(insertDefaultDebugCollectMarkers(mod, level, addrLevel));
  });
  m.def("get_debug_tracked_op_table_json",
        [](ModuleOp mod) { return getDebugTrackedOpTableJson(mod); });
  m.def("get_debug_kernel_metadata_json",
        [](ModuleOp mod) { return getDebugKernelMetadataJson(mod); });
  m.def("get_debug_kernel_id",
        [](ModuleOp mod) { return getDebugKernelId(mod); });
  m.def("get_debug_records_per_instance",
        [](ModuleOp mod) { return getDebugRecordsPerInstance(mod); });
  m.def("get_debug_record_size",
        [](ModuleOp mod) { return getDebugRecordSize(mod); });
  m.def("get_debug_record_layout",
        [](ModuleOp mod) { return getDebugRecordLayout(mod); });
  m.def("get_debug_record_plan_json",
        [](ModuleOp mod) { return getDebugRecordPlanJson(mod); });
  m.def("get_debug_full_dump_payload_bytes_per_instance", [](ModuleOp mod) {
    return getDebugFullDumpPayloadBytesPerInstance(mod);
  });
  m.def("get_debug_full_dump_plan_json",
        [](ModuleOp mod) { return getDebugFullDumpPlanJson(mod); });
  m.def("set_debug_kernel_id_seed", [](ModuleOp mod, const std::string &seed) {
    setDebugKernelIdSeed(mod, seed);
  });
  m.def("set_debug_hidden_arg_abi_enabled", [](ModuleOp mod, bool enabled) {
    setDebugHiddenArgAbiEnabled(mod, enabled);
  });
  m.def("set_debug_addr_level", [](ModuleOp mod, int32_t addrLevel) {
    setDebugAddrLevel(mod, addrLevel);
  });
  m.def("set_debug_census_enabled", &setDebugCensusEnabled);
  m.def("set_debug_dynamic_timeline_options", [](ModuleOp mod, uint32_t program,
                                                 uint32_t actor,
                                                 uint32_t sampleEvery) {
    if (auto error =
            setDebugDynamicTimelineOptions(mod, program, actor, sampleEvery))
      throw py::value_error(llvm::toString(std::move(error)));
  });
  m.attr("GCU_TIMELINE_STORAGE_VERSION") = 2;
  m.attr("GCU_TIMELINE_PUBLISHER_VERSION") = 2;
  m.attr("GCU_TIMELINE_CLOCK_IDENTITY_VERSION") = 1;
  m.def("set_debug_dynamic_timeline_first_last_options",
        [](ModuleOp mod, uint32_t actor, uint32_t sampleEvery,
           uint32_t capacity) {
          if (auto error = setDebugDynamicTimelineFirstLastOptions(
                  mod, actor, sampleEvery, capacity))
            throw py::value_error(llvm::toString(std::move(error)));
        });
  m.def("set_debug_dynamic_publication_work_items",
        [](ModuleOp mod, uint32_t workItems) {
          if (auto error = setDebugDynamicPublicationWorkItems(mod, workItems))
            throw py::value_error(llvm::toString(std::move(error)));
        });
  m.def("set_debug_dynamic_timeline_sites",
        [](ModuleOp mod, const std::vector<uint32_t> &sites) {
          if (auto error = setDebugDynamicTimelineSites(mod, sites))
            throw py::value_error(llvm::toString(std::move(error)));
        });
  m.def("get_debug_dynamic_timeline_site_error", [](ModuleOp mod) {
    auto error =
        mod->getAttrOfType<StringAttr>("flagtree.debug.dynamic_site_error");
    return error ? error.getValue().str() : std::string();
  });
  m.def("set_debug_timeline_enabled", [](ModuleOp mod, bool enabled) {
    setDebugTimelineEnabled(mod, enabled);
  });
  m.def("set_debug_timeline_only",
        [](ModuleOp mod, bool enabled) { setDebugTimelineOnly(mod, enabled); });
  // FlagPrism: the timeline pass selects the target-specific device clock
  // while retaining one shared debugger record format.
  m.def("set_debug_timeline_backend",
        [](ModuleOp mod, const std::string &backend) {
          setDebugTimelineBackend(mod, backend);
        });
  m.def("assign_debug_collect_scope_ids_without_erase", [](ModuleOp mod) {
    return succeeded(assignDebugCollectScopeIdsWithoutErase(mod));
  });
  m.def("assign_debug_op_ids_and_metadata_without_pass_manager",
        [](ModuleOp mod) {
          return succeeded(assignDebugOpIdsAndMetadataWithoutPassManager(mod));
        });
  m.def("erase_debug_collect_markers",
        [](ModuleOp mod) { eraseDebugCollectMarkers(mod); });
  m.def("has_triton_tensor_pointer_types",
        [](ModuleOp mod) { return hasTritonTensorPointerTypes(mod); });
  m.def("add_resolve_debug_scope",
        [](PassManager &pm) { pm.addPass(createResolveDebugScopePass()); });
  m.def("add_assign_debug_op_id",
        [](PassManager &pm) { pm.addPass(createAssignOpIdPass()); });
  m.def("add_insert_instrumentation",
        [](PassManager &pm) { pm.addPass(createInsertInstrumentationPass()); });
  m.def("add_simplify_record_memref_writes", [](PassManager &pm) {
    pm.addPass(createSimplifyRecordMemrefWritesPass());
  });
}
