cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(FlagPrismNativeRecorders LANGUAGES C CXX)
  find_package(LLVM REQUIRED CONFIG)
endif()

function(flagprism_add_recorder name source)
  add_executable(flagprism-${name} "${source}")
  target_compile_features(flagprism-${name} PRIVATE cxx_std_17)
  target_include_directories(flagprism-${name} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
  separate_arguments(llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
  target_compile_options(flagprism-${name} PRIVATE ${llvm_definitions})
  if(NOT LLVM_ENABLE_RTTI)
    target_compile_options(flagprism-${name} PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-rtti>)
  endif()
  if(TARGET LLVMCore)
    target_link_libraries(flagprism-${name} PRIVATE
      LLVMIRReader LLVMTransformUtils LLVMAnalysis LLVMCore LLVMSupport)
  elseif(TARGET LLVM)
    target_link_libraries(flagprism-${name} PRIVATE LLVM)
  else()
    # Some vendor SDKs ship only a monolithic library and export no targets.
    find_library(flagprism_llvm_shared NAMES LLVM
      PATHS ${LLVM_LIBRARY_DIRS} "${LLVM_INSTALL_PREFIX}/lib"
      NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(flagprism-${name} PRIVATE "${flagprism_llvm_shared}")
  endif()
  set_target_properties(flagprism-${name} PROPERTIES OUTPUT_NAME "${name}")
  if(FLAGPRISM_PYTHON_DIR)
    set_target_properties(flagprism-${name} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${FLAGPRISM_PYTHON_DIR}/flagtree/profiler/_bin")
  endif()
endfunction()

if(FLAGPRISM_BACKEND MATCHES "^(all|nvidia)$")
  flagprism_add_recorder(late-timeline late-timeline/late-timeline.cpp)
endif()
foreach(backend IN ITEMS metax hcu amd mthreads tianshu)
  if(FLAGPRISM_BACKEND STREQUAL backend OR FLAGPRISM_BACKEND STREQUAL "all")
    set(recorder "${backend}-timeline")
    flagprism_add_recorder(${recorder} llvm-timeline/recorder.cpp)
    if(NOT backend STREQUAL "metax")
      string(TOUPPER "${backend}" backend_definition)
      target_compile_definitions(flagprism-${recorder} PRIVATE
        FLAGPRISM_${backend_definition}_RECORDER)
    endif()
  endif()
endforeach()
