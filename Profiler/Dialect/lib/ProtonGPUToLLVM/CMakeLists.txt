add_triton_library(ProtonGPUToLLVM
    AllocateProtonGlobalScratchBuffer.cpp
    AllocateProtonSharedMemory.cpp
    PatternProtonGPUOpToLLVM.cpp
    Utility.cpp

    DEPENDS
    ProtonGPUConversionPassIncGen

    LINK_LIBS PUBLIC
    ProtonIR
    ProtonGPUIR
    ProtonAnalysis
)

if(FLAGPRISM_BACKEND MATCHES "^(all|nvidia)$")
  add_subdirectory(ProtonNvidiaGPUToLLVM)
endif()
if(FLAGPRISM_BACKEND MATCHES "^(all|amd)$")
  add_subdirectory(ProtonAMDGPUToLLVM)
endif()
