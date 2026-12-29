set(PROFILER_DRIVER_SOURCES
  Device.cpp
)
if(FLAGPRISM_BACKEND MATCHES "^(all|iluvatar|tianshu)$")
  list(APPEND PROFILER_DRIVER_SOURCES Tianshu/TianshuApi.cpp)
endif()
if(FLAGTREE_PROFILER_CUDA_RUNTIME)
  list(APPEND PROFILER_DRIVER_SOURCES
    GPU/CudaApi.cpp
    GPU/CuptiApi.cpp
  )
endif()
if(FLAGTREE_PROFILER_ROCTRACER_RUNTIME)
  list(APPEND PROFILER_DRIVER_SOURCES
    GPU/HipApi.cpp
    GPU/HsaApi.cpp
    GPU/RoctracerApi.cpp
  )
endif()

add_profiler_library(FlagTreeProfilerDriver ${PROFILER_DRIVER_SOURCES})
