cmake_minimum_required(VERSION 3.24)
option(NEFON_USE_HIP "Build Nefon with AMD ROCm/HIP backend instead of CUDA" OFF)

if(NEFON_USE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx1150" CACHE STRING "AMD HIP target architectures")
    endif()
    project(nefon LANGUAGES C CXX HIP)
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(nefon LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)

if(NEFON_USE_HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(hip CONFIG REQUIRED)
    find_package(hipblas CONFIG REQUIRED)

    set(NEFON_HIP_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat")
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;-gline-tables-only;-Wno-unused-parameter;-Wno-unused-function>"
    )
else()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)

    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
    )
endif()

set(NEFON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
)

set(NEFON_GPU_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/exl3_sm86/moe_trellis_verify.cu
    csrc/exl3_sm86/gemm_trellis_prefill.cu
    csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu
    csrc/attention/ple_engram.cu
    csrc/attention/gated_deltanet_verify.cu
    csrc/attention/qsa_paged_int8.cu
    csrc/attention/tier2_cold_kv.cu
    csrc/photon/post_l2_chunker.cu
    csrc/spec_decode/sampler_248k.cu
    csrc/spec_decode/mtp_drafter.cu
    csrc/spec_decode/dfly2_graph_runner.cu
)

set(NEFON_HOST_SOURCES
    csrc/runtime/safetensors_loader.cpp
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
    csrc/server/http_server.cpp
)

set(NEFON_CORE_SOURCES ${NEFON_GPU_SOURCES} ${NEFON_HOST_SOURCES})

if(NEFON_USE_HIP)
    set_source_files_properties(${NEFON_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
else()
    set_source_files_properties(
        csrc/exl3_sm86/moe_trellis_verify.cu
        PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
    )
endif()

add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
if(NEFON_USE_HIP)
    target_include_directories(nefon_core BEFORE PUBLIC ${NEFON_HIP_COMPAT_DIR})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_compile_definitions(nefon_core PUBLIC NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx12")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX12=1)
    elseif(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX11=1)
    endif()
    target_compile_options(nefon_core PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
        "$<$<COMPILE_LANGUAGE:HIP>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
    )
    target_link_libraries(nefon_core PUBLIC
        hip::host
        roc::hipblas
        ${PCRE2_LIBRARIES}
        Threads::Threads
    )
else()
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::cublas
        ${PCRE2_LIBRARIES}
        Threads::Threads
    )
endif()

add_executable(nefon-serve csrc/server/main_serve.cpp)
target_link_libraries(nefon-serve PRIVATE nefon_core)

option(NEFON_BUILD_TESTS "Build Nefon GPU primitive parity tests" OFF)
if(NEFON_BUILD_TESTS)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_hip_primitives.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(nefon-test-primitives tests/test_hip_primitives.cu)
    target_link_libraries(nefon-test-primitives PRIVATE nefon_core)
endif()
