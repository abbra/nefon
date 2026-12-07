cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
project(hyperfold LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)

add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
)

set(HYPERFOLD_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
)

set(HYPERFOLD_CORE_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/safetensors_loader.cpp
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
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
    csrc/server/http_server.cpp
)

set_source_files_properties(
    csrc/exl3_sm86/moe_trellis_verify.cu
    PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
)

add_library(hyperfold_core STATIC ${HYPERFOLD_CORE_SOURCES})
target_include_directories(hyperfold_core PUBLIC ${HYPERFOLD_INCLUDE_DIRS})
target_link_libraries(hyperfold_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    ${PCRE2_LIBRARIES}
    Threads::Threads
)

add_executable(hyperfold-serve csrc/server/main_serve.cpp)
target_link_libraries(hyperfold-serve PRIVATE hyperfold_core)
