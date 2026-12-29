include(${CMAKE_CURRENT_SOURCE_DIR}/Runtime/Enflame.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/Runtime/CoreX.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/Runtime/CUDA.cmake)
if(NOT FLAGPRISM_BACKEND MATCHES "^(iluvatar|tianshu)$")
  include(${CMAKE_CURRENT_SOURCE_DIR}/Runtime/CANN.cmake)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/Runtime/MUSA.cmake)

add_triton_library(FlagTreeDebuggerRuntime
  Runtime/BufferLayout.cpp
  Runtime/TransferEngine.cpp
)
flagprism_enable_debugger_runtime(FlagTreeDebuggerRuntime)
flagprism_apply_backend_compile_definitions(FlagTreeDebuggerRuntime)
# Native runtime validation reports invalid buffer/launch contracts by
# exception. LLVM's default -fno-exceptions policy is suitable for compiler
# passes, but not this runtime target (also built by the full core graph).
target_compile_options(FlagTreeDebuggerRuntime PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fexceptions>
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/EHsc>
)

add_triton_library(FlagTreeDebuggerFrontend
  Frontend/Bridge.cpp
  Metadata/TrackedOpTable.cpp

  LINK_LIBS PUBLIC
  FlagTreeDebuggerRuntime
  LLVMSupport
)
flagprism_enable_debugger_runtime(FlagTreeDebuggerFrontend)
flagprism_apply_backend_compile_definitions(FlagTreeDebuggerFrontend)
# Bridge owns prepare rollback and preserves SDK exceptions across cleanup.
# Its LLVM add_triton_library target also inherits -fno-exceptions.
target_compile_options(FlagTreeDebuggerFrontend PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fexceptions>
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/EHsc>
)

add_library(FlagTreeDebuggerDecode STATIC
  Metadata/TrackedOpTable.cpp
  Runtime/BufferLayout.cpp
  Decode/Decoder.cpp
  Decode/Reporter.cpp
)
target_link_libraries(FlagTreeDebuggerDecode PUBLIC LLVMSupport)
llvm_update_compile_flags(FlagTreeDebuggerDecode)

add_triton_library(FlagTreeDebugger
  IR/Dialect.cpp
  IR/Ops.cpp
  Metadata/Passes.cpp
  Instrumentation/Collectors.cpp
  Instrumentation/Passes.cpp
  Instrumentation/AscendProgramAnchor.cpp
  Instrumentation/RecordBuilder.cpp
  Instrumentation/Writer.cpp
  Decode/Decoder.cpp
  Decode/Reporter.cpp

  DEPENDS
  FlagTreeDebugTableGen

  LINK_LIBS PUBLIC
  FlagTreeDebuggerFrontend
  FlagTreeDebuggerRuntime
  MLIRArithDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRPass
  MLIRPtrDialect
  MLIRTensorDialect
  TritonIR
  TritonGPUIR
)
flagprism_enable_debugger_runtime(FlagTreeDebugger)
flagprism_apply_backend_compile_definitions(FlagTreeDebugger)

foreach(_flagtree_debugger_target
        FlagTreeDebuggerRuntime
        FlagTreeDebuggerFrontend
        FlagTreeDebuggerDecode
        FlagTreeDebugger)
  target_include_directories(${_flagtree_debugger_target} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/../include>"
  )
endforeach()
