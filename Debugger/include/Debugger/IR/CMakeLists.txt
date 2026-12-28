set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
set(FLAGTREE_DEBUGGER_INCLUDE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
# add_mlir_doc() below builds its own tablegen invocation from the directory's
# INCLUDE_DIRECTORIES property rather than the explicit -I passed to the
# mlir_tablegen() calls, so FlagTreeDebugOps.td's
# include "Debugger/IR/FlagTreeDebugDialect.td" (resolved against this root)
# otherwise fails only for the doc target.
include_directories("${FLAGTREE_DEBUGGER_INCLUDE_ROOT}")

set(LLVM_TARGET_DEFINITIONS FlagTreeDebugOps.td)
mlir_tablegen(Ops.h.inc -gen-op-decls
              -I "${FLAGTREE_DEBUGGER_INCLUDE_ROOT}")
mlir_tablegen(Ops.cpp.inc -gen-op-defs
              -I "${FLAGTREE_DEBUGGER_INCLUDE_ROOT}")
add_mlir_doc(FlagTreeDebugOps FlagTreeDebugOps dialects/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS FlagTreeDebugDialect.td)
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=flagtree_debug
              -I "${FLAGTREE_DEBUGGER_INCLUDE_ROOT}")
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=flagtree_debug
              -I "${FLAGTREE_DEBUGGER_INCLUDE_ROOT}")

add_public_tablegen_target(FlagTreeDebugTableGen)
