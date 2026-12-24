add_triton_ut(
  NAME TestFlagTreeDebuggerInstrumentation
  SRCS InstrumentationTest.cpp
  LIBS
    FlagTreeDebugger
    TritonAnalysis
    TritonGPUIR
    TritonNvidiaGPUIR
    TritonGPUTransforms
    TritonNvidiaGPUTransforms
    TritonTools
)

add_triton_ut(
  NAME FlagTreeDebuggerFrontendTest
  SRCS FrontendBridgeTest.cpp
  LIBS FlagTreeDebuggerFrontend
)
# FrontendBridgeTest exercises createRuntimeBackendAdapter() directly to probe
# per-backend availability; that factory is an internal implementation detail
# of FlagTreeDebuggerRuntime (declared in lib/Runtime/BackendAdapter.h, not
# under include/), so only this test target gets the private header path.
target_include_directories(FlagTreeDebuggerFrontendTest PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../lib")

add_triton_ut(
  NAME FlagTreeDebuggerRuntimeTest
  SRCS RuntimeTransferEngineTest.cpp
  LIBS FlagTreeDebuggerRuntime
)

add_triton_ut(
  NAME DebuggerDecode
  SRCS DecodeTest.cpp
  LIBS
    FlagTreeDebuggerDecode
)

add_triton_ut(
  NAME FlagTreeDebuggerMetadataTest
  SRCS MetadataTest.cpp
  LIBS
    FlagTreeDebuggerDecode
)
