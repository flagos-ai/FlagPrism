cmake_minimum_required(VERSION 3.20)

project(FlagTreeDebuggerRuntimeStandalone LANGUAGES CXX)

option(FLAGTREE_RUN_ENFLAME_HARDWARE_TESTS "Build and run real GCU transfer tests" OFF)

include(${CMAKE_CURRENT_SOURCE_DIR}/HIP.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/Enflame.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/CoreX.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/CUDA.cmake)
if(NOT FLAGPRISM_BACKEND MATCHES "^(iluvatar|tianshu)$")
  include(${CMAKE_CURRENT_SOURCE_DIR}/CANN.cmake)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/MUSA.cmake)
# FlagPrism：standalone MACA transfer validation uses the same SDK discovery.
include(${CMAKE_CURRENT_SOURCE_DIR}/MACA.cmake)
# FlagPrism end

if(NOT COMMAND flagprism_enable_debugger_runtime)
  function(flagprism_enable_debugger_runtime target)
    if(FLAGPRISM_BACKEND MATCHES "^(amd|hcu)$")
      flagtree_debugger_enable_hip(${target})
      return()
    endif()
    # FlagPrism：route standalone MetaX builds to device-backed transfers.
    if(FLAGPRISM_BACKEND STREQUAL "metax")
      flagtree_debugger_enable_maca(${target})
      return()
    endif()
    # FlagPrism end
    if(FLAGPRISM_BACKEND STREQUAL "enflame")
      flagtree_debugger_enable_enflame(${target})
    elseif(FLAGPRISM_BACKEND STREQUAL "mthreads")
      flagtree_debugger_enable_musa(${target})
    elseif(FLAGPRISM_BACKEND MATCHES "^(iluvatar|tianshu)$")
      flagtree_debugger_enable_corex(${target})
    elseif(FLAGPRISM_BACKEND STREQUAL "ascend")
      flagtree_debugger_enable_cann(${target})
    elseif(FLAGPRISM_BACKEND STREQUAL "nvidia")
      flagtree_debugger_enable_cuda(${target})
    else()
      flagtree_debugger_enable_cann(${target})
      flagtree_debugger_enable_corex(${target})
      flagtree_debugger_enable_musa(${target})
      flagtree_debugger_enable_cuda(${target})
    endif()
  endfunction()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

option(FLAGTREE_DEBUGGER_RUNTIME_BUILD_SMOKE_TEST
       "Build a tiny standalone smoke test for the debugger runtime module"
       ON)
option(FLAGTREE_DEBUGGER_RUNTIME_BUILD_TRACE_DEMO
       "Build a standalone trace demo for the debugger runtime module"
       ON)
option(FLAGTREE_DEBUGGER_RUNTIME_BUILD_ASYNC_LOOP_TEST
       "Build a standalone async export loop test for the debugger runtime module"
       ON)

add_library(FlagTreeDebuggerRuntimeStandalone STATIC
  BufferLayout.cpp
  TransferEngine.cpp
)
flagprism_enable_debugger_runtime(FlagTreeDebuggerRuntimeStandalone)

target_include_directories(FlagTreeDebuggerRuntimeStandalone
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

if(FLAGTREE_RUN_ENFLAME_HARDWARE_TESTS)
  if(NOT FLAGPRISM_BACKEND STREQUAL "enflame")
    message(FATAL_ERROR "Enflame hardware tests require FLAGPRISM_BACKEND=enflame")
  endif()
  enable_testing()
  find_library(FLAGTREE_TOPS_RUNTIME topsrt
    HINTS "$ENV{TOPS_HOME}/lib" "$ENV{CAPS_PATH}/lib" "/opt/tops/lib" REQUIRED)
  add_executable(FlagTreeDebuggerEnflameSmokeTest EnflameSmokeTest.cpp)
  target_link_libraries(FlagTreeDebuggerEnflameSmokeTest PRIVATE
    FlagTreeDebuggerRuntimeStandalone "${FLAGTREE_TOPS_RUNTIME}")
  flagtree_debugger_enable_enflame(FlagTreeDebuggerEnflameSmokeTest)
  add_test(NAME FlagTreeDebuggerEnflameSmokeTest COMMAND FlagTreeDebuggerEnflameSmokeTest)
endif()

if(FLAGTREE_DEBUGGER_RUNTIME_BUILD_SMOKE_TEST)
  enable_testing()

  add_executable(FlagTreeDebuggerRuntimeStandaloneSmokeTest
    SmokeTest.cpp
  )
  target_link_libraries(FlagTreeDebuggerRuntimeStandaloneSmokeTest
    PRIVATE
      FlagTreeDebuggerRuntimeStandalone
  )
  flagprism_enable_debugger_runtime(FlagTreeDebuggerRuntimeStandaloneSmokeTest)

  add_test(
    NAME FlagTreeDebuggerRuntimeStandaloneSmokeTest
    COMMAND FlagTreeDebuggerRuntimeStandaloneSmokeTest
  )
endif()

if(FLAGTREE_DEBUGGER_RUNTIME_BUILD_TRACE_DEMO)
  add_executable(FlagTreeDebuggerRuntimeTraceDemo
    RuntimeTraceDemo.cpp
  )
  target_link_libraries(FlagTreeDebuggerRuntimeTraceDemo
    PRIVATE
      FlagTreeDebuggerRuntimeStandalone
  )
  flagprism_enable_debugger_runtime(FlagTreeDebuggerRuntimeTraceDemo)
endif()

if(FLAGTREE_DEBUGGER_RUNTIME_BUILD_ASYNC_LOOP_TEST)
  add_executable(FlagTreeDebuggerRuntimeAsyncLoopTest
    AsyncExportLoopTest.cpp
  )
  target_link_libraries(FlagTreeDebuggerRuntimeAsyncLoopTest
    PRIVATE
      FlagTreeDebuggerRuntimeStandalone
  )
  flagprism_enable_debugger_runtime(FlagTreeDebuggerRuntimeAsyncLoopTest)
endif()

# FlagPrism：run explicit MACA hardware tests without touching unrelated devices.
option(FLAGTREE_RUN_METAX_HARDWARE_TESTS "Build MACA device transfer tests" OFF)
if(FLAGTREE_RUN_METAX_HARDWARE_TESTS)
  if(NOT FLAGPRISM_BACKEND STREQUAL "metax")
    message(FATAL_ERROR "MetaX hardware tests require FLAGPRISM_BACKEND=metax")
  endif()
  enable_testing()
  add_executable(FlagTreeDebuggerMetaxSmokeTest MetaxSmokeTest.cpp)
  target_link_libraries(FlagTreeDebuggerMetaxSmokeTest PRIVATE FlagTreeDebuggerRuntimeStandalone)
  flagtree_debugger_enable_maca(FlagTreeDebuggerMetaxSmokeTest)
  add_test(NAME FlagTreeDebuggerMetaxSmokeTest COMMAND FlagTreeDebuggerMetaxSmokeTest)
endif()
# FlagPrism end

option(FLAGTREE_RUN_HCU_HARDWARE_TESTS "Build HIP device transfer tests" OFF)
if(FLAGTREE_RUN_HCU_HARDWARE_TESTS)
  if(NOT FLAGPRISM_BACKEND STREQUAL "hcu")
    message(FATAL_ERROR "HCU hardware tests require FLAGPRISM_BACKEND=hcu")
  endif()
  enable_testing()
  add_executable(FlagTreeDebuggerHipSmokeTest HipSmokeTest.cpp)
  target_link_libraries(FlagTreeDebuggerHipSmokeTest PRIVATE FlagTreeDebuggerRuntimeStandalone)
  flagtree_debugger_enable_hip(FlagTreeDebuggerHipSmokeTest)
  add_test(NAME FlagTreeDebuggerHipSmokeTest COMMAND FlagTreeDebuggerHipSmokeTest)
endif()
