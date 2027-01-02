cmake_minimum_required(VERSION 3.24)
option(NEFON_USE_HIP "Build Nefon with AMD ROCm/HIP backend instead of CUDA" OFF)

if(NEFON_USE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx1150" CACHE STRING "AMD HIP target architectures")
    endif()
    project(nefon VERSION 0.7.33 LANGUAGES C CXX HIP)
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(nefon VERSION 0.7.33 LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
pkg_check_modules(LIBCURL libcurl)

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
    csrc/runtime/mapped_host_store.cu
    csrc/runtime/in_graph_moe_cache.cu
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/runtime/fixed_frame_kv.cu
    csrc/runtime/qwen4_dflash2.cu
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
    csrc/spec_decode/mtp_nanospec.cu
    csrc/spec_decode/dfly2_graph_runner.cu
    csrc/inkling2/inkling2_primitives.cu
    csrc/inkling2/inkling2_moe.cu
    csrc/inkling2/inkling2_exl3.cu
    csrc/inkling2/inkling2_weights.cu
    csrc/inkling2/inkling2_engine.cu
    csrc/inkling2/inkling2_dspark.cu
    csrc/inkling2/inkling2_dflash2.cu
    csrc/qwen4exp/ggml_quants.cu
    csrc/qwen4exp/ggml_quants_iq_decode.cu
    csrc/qwen4exp/ggml_quants_iq_wmma.cu
    csrc/qwen4exp/ggml_quants_q4k.cu
    csrc/qwen4exp/ggml_quants_u16.cu
    csrc/qwen4exp/qwen4exp_kernels.cu
    csrc/qwen4exp/qwen4exp_moe.cu
    csrc/qwen4exp/qwen4exp_engine.cu
    csrc/qwen4exp/qwen4exp_draft.cu
    csrc/muse_glimmer/muse_glimmer_kernels.cu
    csrc/muse_glimmer/muse_glimmer_engine.cu
    csrc/muse_glimmer/muse_glimmer_dflash2.cu
    csrc/muse_glimmer/muse_glimmer_eagle3.cu
    csrc/muse_glimmer/muse_glimmer_mtp1.cu
    csrc/muse_glimmer/muse_glimmer_vision_gpu.cu
)

set(NEFON_HOST_SOURCES
    csrc/runtime/safetensors_loader.cpp
    csrc/runtime/prefix_disk_spill.cpp
    csrc/runtime/prefix_spill_compact.cpp
    csrc/runtime/gguf_loader.cpp
    csrc/exl3_sm86/cpu_exl3_moe.cpp
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
      csrc/multimodal/video_ingest.cpp
      csrc/multimodal/vision_tower.cpp
    csrc/server/http_server.cpp
    csrc/spec_decode/constrained_grammar.cpp
    csrc/memory/lsa_memory_bank.cpp
    csrc/inkling2/inkling2_chat.cpp
    csrc/inkling2/inkling2_http_server.cpp
    csrc/qwen4exp/qwen4exp_http_server.cpp
    csrc/muse_glimmer/muse_glimmer_chat.cpp
    csrc/muse_glimmer/muse_glimmer_frspec_d2t.cpp
    csrc/muse_glimmer/muse_glimmer_vision.cpp
    csrc/muse_glimmer/muse_glimmer_http_server.cpp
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
target_compile_definitions(nefon_core PUBLIC NEFON_VERSION="${PROJECT_VERSION}")
if(LIBCURL_FOUND)
    target_compile_definitions(nefon_core PUBLIC NEFON_HAS_CURL=1)
    target_include_directories(nefon_core PUBLIC ${LIBCURL_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC ${LIBCURL_LIBRARIES})
endif()
if(NOT NEFON_USE_HIP)
    target_sources(nefon_core PRIVATE
        csrc/dsv41/dsv41_weights.cu
        csrc/dsv41/dsv41_kernels.cu
        csrc/dsv41/dsv41_tp4_comm.cu
        csrc/dsv41/dsv41_paged_kv.cu
        csrc/dsv41/dsv41_engine.cu
        csrc/dsv41/dsv41_engine_tp4.cu
        csrc/dsv41/dsv41_vision.cu
        csrc/dsv41/dsv41_sidecar.cu
        csrc/dsv41/dsv41_tokenizer.cpp
        csrc/dsv41/dsv41_http_server.cpp
        csrc/dsv41/dsv41_cpu_exl3.cpp
    )
    target_compile_definitions(nefon_core PUBLIC NEFON_HAS_DSV41=1)
    set_source_files_properties(csrc/dsv41/dsv41_tp4_comm.cu PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-march=native>")
endif()
if(NEFON_USE_HIP)
    target_include_directories(nefon_core BEFORE PUBLIC ${NEFON_HIP_COMPAT_DIR})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_compile_definitions(nefon_core PUBLIC NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx12")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX12=1)
    elseif(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX11=1)
        if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx115")
            target_compile_definitions(nefon_core PUBLIC NEFON_HIP_ARCH_RDNA35=1)
        endif()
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
      OpenMP::OpenMP_CXX
    )
else()
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::cublas
        ${PCRE2_LIBRARIES}
        Threads::Threads
      OpenMP::OpenMP_CXX
    )
endif()

add_executable(nefon-serve csrc/server/main_serve.cpp)
target_link_libraries(nefon-serve PRIVATE nefon_core)

add_executable(nefon-lsa-dump csrc/tools/lsa_dump.cpp)
target_link_libraries(nefon-lsa-dump PRIVATE nefon_core)

if(NEFON_USE_HIP)
    set_source_files_properties(csrc/tools/main_calibrate_photon.cu PROPERTIES LANGUAGE HIP)
endif()
add_executable(nefon-calibrate-photon csrc/tools/main_calibrate_photon.cu)
target_link_libraries(nefon-calibrate-photon PRIVATE nefon_core)

add_executable(nefon-mtp1-calib csrc/muse_glimmer/mtp1_calib_dump.cpp)
target_link_libraries(nefon-mtp1-calib PRIVATE nefon_core)

add_executable(nefon-eagle3-calib csrc/muse_glimmer/eagle3_calib_dump.cpp)
target_link_libraries(nefon-eagle3-calib PRIVATE nefon_core)

if(NEFON_USE_HIP)
    set_source_files_properties(csrc/muse_glimmer/eagle3_train.cu PROPERTIES LANGUAGE HIP)
endif()
add_executable(nefon-eagle3-train csrc/muse_glimmer/eagle3_train.cu)
target_link_libraries(nefon-eagle3-train PRIVATE nefon_core)

# ---------------------------------------------------------------------------
# Tests. `ctest` in the build dir runs every test that needs no model weights.
#   NEFON_TEST_MODEL_DIR: when set, the model-backed tests are registered as well
#   (they also need the PHOTON / DFly2 adapters, see the test file headers).
#   tests/test_photon_prefix_e2e.py is a client for a running nefon-serve and is run
#   by hand: python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902
# ---------------------------------------------------------------------------
include(CTest)
set(NEFON_TEST_MODEL_DIR "" CACHE PATH
    "Qwen4-35B-A3B EXL3 model directory; when set, model-backed tests are registered in ctest")
if(BUILD_TESTING)
    if(NEFON_USE_HIP)
        set_source_files_properties(
            tests/test_prefix_ring_cache.cu tests/test_photon_prefix_capture.cu
            tests/test_tier2_hot_tier.cu tests/test_hip_fused_parity.cu tests/test_qsa_lora.cu
            tests/test_ple_decode_parity.cu tests/test_df2_fused_kv.cu tests/test_mtp_window_ring.cu
            tests/test_hip_splitk_fusion.cu tests/test_kvarn_pp_scale.cu tests/test_shared_expert_lora.cu
            tests/test_mtp_nanospec.cu tests/test_statetier_imprint.cu tests/test_muse_glimmer.cu tests/test_spinormind_sparse.cu
            tests/test_fixed_frame_kv.cu tests/test_mtp_idx_reuse.cu
            tests/test_mtp_graph_telemetry.cu
            tests/test_exl3_multi_bpw.cu tests/test_exl3_mixed_bitrate.cu
            tests/test_mapped_host_store.cu tests/test_moe_cache_fill_ldcs.cu tests/test_moe_cache_gpu_lru.cu
            tests/test_moe_cache_exl3_graph.cu tests/test_moe_cache_prefill_borrow.cu
            tests/test_hyperfold_moe_cache_fit.cu tests/bench_chonk_moe_cache.cu
            tests/test_qwen4exp_moe_cache_parity.cu
            PROPERTIES LANGUAGE HIP)
    endif()
    # Streaming UTF-8 decoder (CPU).
    add_executable(test_utf8_stream tests/test_utf8_stream.cpp)
    target_link_libraries(test_utf8_stream PRIVATE nefon_core)
    add_test(NAME utf8_stream COMMAND test_utf8_stream)

    add_executable(test_prefix_hash_chain tests/test_prefix_hash_chain.cpp)
    target_link_libraries(test_prefix_hash_chain PRIVATE nefon_core)
    add_test(NAME prefix_hash_chain COMMAND test_prefix_hash_chain)

    # Tool-call parameter decoding (CPU).
    add_executable(test_tool_call_params tests/test_tool_call_params.cpp)
    target_link_libraries(test_tool_call_params PRIVATE nefon_core)
    add_test(NAME tool_call_params COMMAND test_tool_call_params)
    # GaaD-lite XML <tool_call> jump-forward drafter (CPU).
    add_executable(test_gaad_lite tests/test_gaad_lite.cpp)
    target_link_libraries(test_gaad_lite PRIVATE nefon_core)
    add_test(NAME gaad_lite COMMAND test_gaad_lite)

    add_executable(test_prefix_disk_spill tests/test_prefix_disk_spill.cpp)
    target_link_libraries(test_prefix_disk_spill PRIVATE nefon_core)
    add_test(NAME prefix_disk_spill COMMAND test_prefix_disk_spill)

    # Video/image ingestion: source policy, sniffing, base64, token planning, placeholders (CPU).
    add_executable(test_video_ingest tests/test_video_ingest.cpp)
    target_link_libraries(test_video_ingest PRIVATE nefon_core)
    add_test(NAME video_ingest COMMAND test_video_ingest)

    # Vision tower: real weights, embed shape + finiteness (CPU ViT; needs a CUDA
    # context for the safetensors pinned staging buffer). Skips without a model.
    add_executable(test_vision_tower_weights tests/test_vision_tower_weights.cpp)
    target_link_libraries(test_vision_tower_weights PRIVATE nefon_core)
    add_test(NAME vision_tower_weights COMMAND test_vision_tower_weights)

    # Chat encoder: text-only parity + multimodal placeholder / injection contracts (CPU).
    add_executable(test_multimodal_encoder tests/test_multimodal_encoder.cpp)
    target_link_libraries(test_multimodal_encoder PRIVATE nefon_core)
    add_test(NAME multimodal_encoder COMMAND test_multimodal_encoder)

    # HTTP server helper contracts (CPU).
    add_executable(test_server_helpers tests/test_server_helpers.cpp)
    target_link_libraries(test_server_helpers PRIVATE nefon_core)
    add_test(NAME server_helpers COMMAND test_server_helpers)

    # In-Graph MoE cache: 8-class Decayed-CRF LRU policy golden model (CPU, 0 VRAM).
    add_executable(test_moe_cache_policy tests/test_moe_cache_policy.cpp)
    target_link_libraries(test_moe_cache_policy PRIVATE nefon_core)
    add_test(NAME moe_cache_policy COMMAND test_moe_cache_policy)

    # In-Graph MoE cache: streaming __ldcs fill kernels (GPU, < 16 MiB VRAM).
    add_executable(test_moe_cache_fill_ldcs tests/test_moe_cache_fill_ldcs.cu)
    target_link_libraries(test_moe_cache_fill_ldcs PRIVATE nefon_core)
    add_test(NAME moe_cache_fill_ldcs COMMAND test_moe_cache_fill_ldcs)
    set_tests_properties(moe_cache_fill_ldcs PROPERTIES LABELS "gpu")

    # In-Graph MoE cache: GPU-resident assign/book kernels, bit-exact vs CPU golden
    # model (GPU, < 8 MiB VRAM).
    add_executable(test_moe_cache_gpu_lru tests/test_moe_cache_gpu_lru.cu)
    target_link_libraries(test_moe_cache_gpu_lru PRIVATE nefon_core)
    add_test(NAME moe_cache_gpu_lru COMMAND test_moe_cache_gpu_lru)
    set_tests_properties(moe_cache_gpu_lru PROPERTIES LABELS "gpu")

    # In-Graph MoE cache: Exl3FlatMoeOp split-join + single-CUDA-graph multi-layer
    # end-to-end (GPU, < 24 MiB VRAM).
    add_executable(test_moe_cache_exl3_graph tests/test_moe_cache_exl3_graph.cu)
    target_link_libraries(test_moe_cache_exl3_graph PRIVATE nefon_core)
    add_test(NAME moe_cache_exl3_graph COMMAND test_moe_cache_exl3_graph)
    set_tests_properties(moe_cache_exl3_graph PROPERTIES LABELS "gpu")

    # In-Graph MoE cache: selective prefill streaming with borrowed VRAM (M > 32,
    # GPU, < 24 MiB VRAM).
    add_executable(test_moe_cache_prefill_borrow tests/test_moe_cache_prefill_borrow.cu)
    target_link_libraries(test_moe_cache_prefill_borrow PRIVATE nefon_core)
    add_test(NAME moe_cache_prefill_borrow COMMAND test_moe_cache_prefill_borrow)
    set_tests_properties(moe_cache_prefill_borrow PROPERTIES LABELS "gpu")
    # In-Graph MoE cache: HyperFoldEngine --moe-cache-fit budget planner, CLI flags,
    # and synthetic EXL3 resident-scales + cached-trellis parity (GPU, < 32 MiB VRAM).
    add_executable(test_hyperfold_moe_cache_fit tests/test_hyperfold_moe_cache_fit.cu)
    target_link_libraries(test_hyperfold_moe_cache_fit PRIVATE nefon_core)
    add_test(NAME hyperfold_moe_cache_fit COMMAND test_hyperfold_moe_cache_fit)
    set_tests_properties(hyperfold_moe_cache_fit PROPERTIES LABELS "gpu")

    # In-Graph MoE cache: Qwen4ExpMoePool (GGUF heterogeneous quants, top-K=10)
    # legacy vs InGraphMoeCache parity + single-CUDA-graph 2-layer replay (GPU, < 48 MiB VRAM).
    add_executable(test_qwen4exp_moe_cache_parity tests/test_qwen4exp_moe_cache_parity.cu)
    target_link_libraries(test_qwen4exp_moe_cache_parity PRIVATE nefon_core)
    add_test(NAME qwen4exp_moe_cache_parity COMMAND test_qwen4exp_moe_cache_parity)
    set_tests_properties(qwen4exp_moe_cache_parity PROPERTIES LABELS "gpu")
    # Standalone PCIe roofline & single-CUDA-Graph Zipf-85% micro-benchmark (not registered in CTest).
    add_executable(bench_chonk_moe_cache tests/bench_chonk_moe_cache.cu)
    target_link_libraries(bench_chonk_moe_cache PRIVATE nefon_core)

    # Exact FP64 OpenAI logprobs + binary NFLG v1 eval-logits / KL / PPL unit tests (CPU).
    add_executable(test_eval_logits tests/test_eval_logits.cpp)
    target_include_directories(test_eval_logits PRIVATE ${NEFON_INCLUDE_DIRS})
    add_test(NAME eval_logits COMMAND test_eval_logits)

    # Layer-0 lookahead async io_uring NVMe prefetch for Engram/PLE tables (CPU, Issue #30).
    add_executable(test_ple_async_io tests/test_ple_async_io.cpp)
    target_include_directories(test_ple_async_io PRIVATE ${NEFON_INCLUDE_DIRS})
    target_link_libraries(test_ple_async_io PRIVATE Threads::Threads)
    add_test(NAME ple_async_io COMMAND test_ple_async_io)

    # Native C++20 constrained decoding: JSON object / JSON Schema / Qwen4 XML
    # tool-call grammar, token bitmask cache, forced-token fast path (CPU).
    add_executable(test_poly_constrained_grammar tests/test_poly_constrained_grammar.cpp)
    target_link_libraries(test_poly_constrained_grammar PRIVATE nefon_core)
    add_test(NAME poly_constrained_grammar COMMAND test_poly_constrained_grammar)
    # Source guard: no popen()/system()/fork() in server code (shell injection /
    # fork() -> ENOMEM after cudaHostRegister of hugepage arenas).
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME no_fork_or_shell
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_fork_or_shell.py
                         ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CMAKE_CURRENT_SOURCE_DIR}/include)
        add_test(NAME quality_matrix_cli
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quality_matrix_cli.py)
    endif()

    add_executable(test_prefix_ring_cache tests/test_prefix_ring_cache.cu)
    target_link_libraries(test_prefix_ring_cache PRIVATE nefon_core)
    add_test(NAME prefix_ring_cache COMMAND test_prefix_ring_cache)
    set_tests_properties(prefix_ring_cache PROPERTIES LABELS "gpu")

    add_executable(test_statetier_imprint tests/test_statetier_imprint.cu)
    target_link_libraries(test_statetier_imprint PRIVATE nefon_core)
    add_test(NAME statetier_imprint COMMAND test_statetier_imprint)
    set_tests_properties(statetier_imprint PROPERTIES LABELS "gpu")

    add_executable(test_tier2_hot_tier tests/test_tier2_hot_tier.cu)
    target_link_libraries(test_tier2_hot_tier PRIVATE nefon_core)
    add_test(NAME tier2_hot_tier COMMAND test_tier2_hot_tier)
    set_tests_properties(tier2_hot_tier PROPERTIES LABELS "gpu")

    # Fused-path parity for PR #20 (HC single-pass, multi-WHT, GDN prefill, MTP norm+WHT).
    add_executable(test_hip_fused_parity tests/test_hip_fused_parity.cu)
    target_link_libraries(test_hip_fused_parity PRIVATE nefon_core)
    add_test(NAME hip_fused_parity COMMAND test_hip_fused_parity)
    set_tests_properties(hip_fused_parity PROPERTIES LABELS "gpu")

    # Windowed-MTP sliding sink+ring parity / wrap / rollback (synthetic weights, GPU).
    add_executable(test_mtp_window_ring tests/test_mtp_window_ring.cu)
    target_link_libraries(test_mtp_window_ring PRIVATE nefon_core)
    add_test(NAME mtp_window_ring COMMAND test_mtp_window_ring)
    set_tests_properties(mtp_window_ring PROPERTIES LABELS "gpu")

    # NanoSpec sub-vocab INT8 MTP LM-head parity / dedup / FIFO / disabled-noop (GPU).
    add_executable(test_mtp_nanospec tests/test_mtp_nanospec.cu)
    target_link_libraries(test_mtp_nanospec PRIVATE nefon_core)
    add_test(NAME mtp_nanospec COMMAND test_mtp_nanospec)
    set_tests_properties(mtp_nanospec PROPERTIES LABELS "gpu")

    # HIP M=1 Split-K / MoE router epilogue fusion parity (fuse=0 vs fuse=1).
    add_executable(test_hip_splitk_fusion tests/test_hip_splitk_fusion.cu)
    target_link_libraries(test_hip_splitk_fusion PRIVATE nefon_core)
    add_test(NAME hip_splitk_fusion COMMAND test_hip_splitk_fusion)
    set_tests_properties(hip_splitk_fusion PROPERTIES LABELS "gpu")

    # MTP Step-0 QSA indexer reuse + forced-tool LM-head skip parity (synthetic weights, GPU).
    add_executable(test_mtp_idx_reuse tests/test_mtp_idx_reuse.cu)
    target_link_libraries(test_mtp_idx_reuse PRIVATE nefon_core)
    add_test(NAME mtp_idx_reuse COMMAND test_mtp_idx_reuse)
    set_tests_properties(mtp_idx_reuse PROPERTIES LABELS "gpu")

    # Graph-captured K-step MTP draft loop parity across dense/sparse regimes (Issue #29, GPU).
    add_executable(test_mtp_graph_telemetry tests/test_mtp_graph_telemetry.cu)
    target_link_libraries(test_mtp_graph_telemetry PRIVATE nefon_core)
    add_test(NAME mtp_graph_telemetry COMMAND test_mtp_graph_telemetry)
    set_tests_properties(mtp_graph_telemetry PROPERTIES LABELS "gpu")

    # PLE fused key/value projection decode parity for M = 1, 2, 4, 6, 7, 8 (CPU FP32 reference).
    add_executable(test_ple_decode_parity tests/test_ple_decode_parity.cu)
    target_link_libraries(test_ple_decode_parity PRIVATE nefon_core)
    add_test(NAME ple_decode_parity COMMAND test_ple_decode_parity)
    set_tests_properties(ple_decode_parity PROPERTIES LABELS "gpu")

    # DFlash2 fused Q8 K/V projection decode parity for M = 1..8 against baseline.
    add_executable(test_df2_fused_kv tests/test_df2_fused_kv.cu)
    target_link_libraries(test_df2_fused_kv PRIVATE nefon_core)
    add_test(NAME df2_fused_kv COMMAND test_df2_fused_kv)
    set_tests_properties(df2_fused_kv PROPERTIES LABELS "gpu")

    # CPU-only: PHOTON-DSA v3 Tri-Signal + Hybrid Structural/Needle selector regression tests.
    add_executable(test_photon_dsa_v3 tests/test_photon_dsa_v3.cpp)
    target_include_directories(test_photon_dsa_v3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_dsa_v3 COMMAND test_photon_dsa_v3)

    # CPU-only: Shared Okapi BM25 + identifier sub-token + starved-entity + MMR selector tests.
    add_executable(test_photon_bm25_mmr tests/test_photon_bm25_mmr.cpp)
    target_include_directories(test_photon_bm25_mmr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_bm25_mmr COMMAND test_photon_bm25_mmr)

    # CPU-only: Atomic tool-schema parser, [Tool Directory], and BM25+MMR schema selection tests.
    add_executable(test_tool_schema_index tests/test_tool_schema_index.cpp)
    target_include_directories(test_tool_schema_index PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME tool_schema_index COMMAND test_tool_schema_index)

    # CPU-only: Bounded log-mass attention logit bias helper tests.
    add_executable(test_bounded_log_mass_bias tests/test_bounded_log_mass_bias.cpp)
    target_include_directories(test_bounded_log_mass_bias PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME bounded_log_mass_bias COMMAND test_bounded_log_mass_bias)

    # EXL3 multi-BPW dequant + linear parity (K = 1,2,3,4,5,6,8).
    add_executable(test_exl3_multi_bpw tests/test_exl3_multi_bpw.cu)
    target_link_libraries(test_exl3_multi_bpw PRIVATE nefon_core)
    add_test(NAME exl3_multi_bpw COMMAND test_exl3_multi_bpw)
    set_tests_properties(exl3_multi_bpw PROPERTIES LABELS "gpu")

    # EXL3 half-bit (2.5/3.5/4.5/5.5) + integer + mul1/mcg + mixed-bitrate MoE GPU parity (Issue #26).
    add_executable(test_exl3_mixed_bitrate tests/test_exl3_mixed_bitrate.cu)
    target_link_libraries(test_exl3_mixed_bitrate PRIVATE nefon_core)
    add_test(NAME exl3_mixed_bitrate COMMAND test_exl3_mixed_bitrate)
    set_tests_properties(exl3_mixed_bitrate PROPERTIES LABELS "gpu")

    # CPU-only sweep over the PHOTON prefix layout guards (front anchor, split, leaf).
    add_executable(test_photon_prefix_layout tests/test_photon_prefix_layout.cpp)
    target_include_directories(test_photon_prefix_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_prefix_layout COMMAND test_photon_prefix_layout)

    # CPU-only: how a client's thinking budget combines with the server default.
    add_executable(test_think_budget tests/test_think_budget.cpp)
    target_include_directories(test_think_budget PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME think_budget COMMAND test_think_budget)

    # CPU-only: LSA pre-RoPE NEOX inverse rotation roundtrip.
    add_executable(test_lsa_rope_utils tests/test_lsa_rope_utils.cpp)
    target_include_directories(test_lsa_rope_utils PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME lsa_rope_utils COMMAND test_lsa_rope_utils)

    # CPU-only: Phase-1 Multi-Tenant PHOTON-LSA Memory Bank + KVGov Boundary Salting + Auth/ACL.
    add_executable(test_lsa_memory_bank tests/test_lsa_memory_bank.cpp)
    target_link_libraries(test_lsa_memory_bank PRIVATE nefon_core)
    add_test(NAME lsa_memory_bank COMMAND test_lsa_memory_bank)

    # Prefix-hit telemetry classifier + CacheScout async prefetch worker (CPU).
    add_executable(test_prefix_scout tests/test_prefix_scout.cpp)
    target_include_directories(test_prefix_scout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_prefix_scout PRIVATE Threads::Threads)
    add_test(NAME prefix_scout COMMAND test_prefix_scout)

    # CPU-only: EVICT-lite MTP cost-utility planner (header-only, no GPU needed).
    add_executable(test_evict_mtp tests/test_evict_mtp.cpp)
    target_include_directories(test_evict_mtp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME evict_mtp COMMAND test_evict_mtp)

    # CPU-only: Bandwidth-bounded expert-coalesced speculative tree pruner (Issue #34).
    add_executable(test_spec_tree_pruner tests/test_spec_tree_pruner.cpp)
    target_include_directories(test_spec_tree_pruner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME spec_tree_pruner COMMAND test_spec_tree_pruner)

    # Inkling-2 config schedule + NVFP4 / MXFP8 dequant primitives (GPU).
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_nvfp4_mxfp8.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_primitives.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_moe.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_engine.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_kvarn_kv.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_ggml_quants.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_qwen4exp_draft.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_hip_qsa_parity.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_mtp_idx_reuse.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_qsa_int8_indexer.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_photon_mixed_chunker.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_paged_cow_batch.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_mtp_sidecar_catchup.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_photon_calibrate_roundtrip.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_moe_fanout_telemetry.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_cpu_exl3_moe.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_attn_match_spill_compact.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(test_ggml_quants tests/test_ggml_quants.cu)
    target_link_libraries(test_ggml_quants PRIVATE nefon_core)
    add_test(NAME ggml_quants COMMAND test_ggml_quants)
    set_tests_properties(ggml_quants PROPERTIES LABELS "gpu")
    add_executable(test_qwen4exp_draft tests/test_qwen4exp_draft.cu)
    target_link_libraries(test_qwen4exp_draft PRIVATE nefon_core)
    add_test(NAME qwen4exp_draft COMMAND test_qwen4exp_draft)
    set_tests_properties(qwen4exp_draft PROPERTIES LABELS "gpu")
    add_executable(test_kvarn_kv tests/test_kvarn_kv.cu)
    target_link_libraries(test_kvarn_kv PRIVATE nefon_core)
    add_test(NAME kvarn_kv COMMAND test_kvarn_kv)
    set_tests_properties(kvarn_kv PROPERTIES LABELS "gpu")
    add_executable(test_kvarn_pp_scale tests/test_kvarn_pp_scale.cu)
    target_link_libraries(test_kvarn_pp_scale PRIVATE nefon_core)
    add_test(NAME kvarn_pp_scale COMMAND test_kvarn_pp_scale)
    set_tests_properties(kvarn_pp_scale PROPERTIES LABELS "gpu")
    add_executable(test_hip_qsa_parity tests/test_hip_qsa_parity.cu)
    target_link_libraries(test_hip_qsa_parity PRIVATE nefon_core)
    add_test(NAME hip_qsa_parity COMMAND test_hip_qsa_parity)
    set_tests_properties(hip_qsa_parity PROPERTIES LABELS "gpu")
    add_executable(test_qsa_int8_indexer tests/test_qsa_int8_indexer.cu)
    target_link_libraries(test_qsa_int8_indexer PRIVATE nefon_core)
    add_test(NAME qsa_int8_indexer COMMAND test_qsa_int8_indexer)
    set_tests_properties(qsa_int8_indexer PROPERTIES LABELS "gpu")
    add_executable(test_photon_mixed_chunker tests/test_photon_mixed_chunker.cu)
    target_link_libraries(test_photon_mixed_chunker PRIVATE nefon_core)
    add_test(NAME photon_mixed_chunker COMMAND test_photon_mixed_chunker)
    set_tests_properties(photon_mixed_chunker PROPERTIES LABELS "gpu")
    add_executable(test_paged_cow_batch tests/test_paged_cow_batch.cu)
    target_link_libraries(test_paged_cow_batch PRIVATE nefon_core)
    add_test(NAME paged_cow_batch COMMAND test_paged_cow_batch)
    set_tests_properties(paged_cow_batch PROPERTIES LABELS "gpu")
    add_executable(test_mtp_sidecar_catchup tests/test_mtp_sidecar_catchup.cu)
    target_link_libraries(test_mtp_sidecar_catchup PRIVATE nefon_core)
    add_test(NAME mtp_sidecar_catchup COMMAND test_mtp_sidecar_catchup)
    set_tests_properties(mtp_sidecar_catchup PROPERTIES LABELS "gpu")
    add_executable(test_photon_calibrate_roundtrip tests/test_photon_calibrate_roundtrip.cu)
    target_link_libraries(test_photon_calibrate_roundtrip PRIVATE nefon_core)
    add_test(NAME photon_calibrate_roundtrip COMMAND test_photon_calibrate_roundtrip)
    set_tests_properties(photon_calibrate_roundtrip PROPERTIES LABELS "gpu")
    add_executable(test_moe_fanout_telemetry tests/test_moe_fanout_telemetry.cu)
    target_link_libraries(test_moe_fanout_telemetry PRIVATE nefon_core)
    add_test(NAME moe_fanout_telemetry COMMAND test_moe_fanout_telemetry)
    set_tests_properties(moe_fanout_telemetry PROPERTIES LABELS "gpu")
    add_executable(test_cpu_exl3_moe tests/test_cpu_exl3_moe.cu)
    target_link_libraries(test_cpu_exl3_moe PRIVATE nefon_core)
    add_test(NAME cpu_exl3_moe COMMAND test_cpu_exl3_moe)
    set_tests_properties(cpu_exl3_moe PROPERTIES LABELS "gpu")
    add_executable(test_attn_match_spill_compact tests/test_attn_match_spill_compact.cu)
    target_link_libraries(test_attn_match_spill_compact PRIVATE nefon_core)
    add_test(NAME attn_match_spill_compact COMMAND test_attn_match_spill_compact)
    set_tests_properties(attn_match_spill_compact PROPERTIES LABELS "gpu")
    add_executable(test_nvfp4_mxfp8 tests/test_nvfp4_mxfp8.cu)
    target_link_libraries(test_nvfp4_mxfp8 PRIVATE nefon_core)
    add_test(NAME nvfp4_mxfp8 COMMAND test_nvfp4_mxfp8)
    set_tests_properties(nvfp4_mxfp8 PROPERTIES LABELS "gpu")

    add_executable(test_qsa_lora tests/test_qsa_lora.cu)
    target_link_libraries(test_qsa_lora PRIVATE nefon_core)
    add_test(NAME qsa_lora COMMAND test_qsa_lora)
    set_tests_properties(qsa_lora PROPERTIES LABELS "gpu")

    # PEFT Shared-Expert LoRA loader + GPU parity across M=1, 4, 32 (rank=0, 32, 64).
    add_executable(test_shared_expert_lora tests/test_shared_expert_lora.cu)
    target_link_libraries(test_shared_expert_lora PRIVATE nefon_core)
    add_test(NAME shared_expert_lora COMMAND test_shared_expert_lora)
    set_tests_properties(shared_expert_lora PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_primitives tests/test_inkling2_primitives.cu)
    target_link_libraries(test_inkling2_primitives PRIVATE nefon_core)
    add_test(NAME inkling2_primitives COMMAND test_inkling2_primitives)
    set_tests_properties(inkling2_primitives PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_moe tests/test_inkling2_moe.cu)
    target_link_libraries(test_inkling2_moe PRIVATE nefon_core)
    add_test(NAME inkling2_moe COMMAND test_inkling2_moe)
    set_tests_properties(inkling2_moe PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_engine tests/test_inkling2_engine.cu)
    target_link_libraries(test_inkling2_engine PRIVATE nefon_core)
    add_test(NAME inkling2_engine COMMAND test_inkling2_engine)
    set_tests_properties(inkling2_engine PROPERTIES LABELS "gpu")

    if(NOT NEFON_USE_HIP)
        add_executable(test_dsv41_tokenizer tests/test_dsv41_tokenizer.cpp)
        target_link_libraries(test_dsv41_tokenizer PRIVATE nefon_core)
        add_test(NAME dsv41_tokenizer COMMAND test_dsv41_tokenizer)

        add_executable(test_dsv41_dsml tests/test_dsv41_dsml.cpp)
        target_link_libraries(test_dsv41_dsml PRIVATE nefon_core)
        add_test(NAME dsv41_dsml COMMAND test_dsv41_dsml)

        add_executable(test_dsv41_dsa_v2 tests/test_dsv41_dsa_v2.cpp)
        target_link_libraries(test_dsv41_dsa_v2 PRIVATE nefon_core)
        add_test(NAME dsv41_dsa_v2 COMMAND test_dsv41_dsa_v2)

        add_executable(test_dsv41_vision tests/test_dsv41_vision.cu)
        target_link_libraries(test_dsv41_vision PRIVATE nefon_core)
        add_test(NAME dsv41_vision COMMAND test_dsv41_vision)
        set_tests_properties(dsv41_vision PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_weights tests/test_dsv41_weights.cu)
        target_link_libraries(test_dsv41_weights PRIVATE nefon_core)
        add_test(NAME dsv41_weights COMMAND test_dsv41_weights)
        set_tests_properties(dsv41_weights PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_engram_io tests/test_dsv41_engram_io.cpp)
        target_link_libraries(test_dsv41_engram_io PRIVATE nefon_core)
        add_test(NAME dsv41_engram_io COMMAND test_dsv41_engram_io)

        add_executable(test_dsv41_fp4_kv_parity tests/test_dsv41_fp4_kv_parity.cu)
        target_link_libraries(test_dsv41_fp4_kv_parity PRIVATE nefon_core)
        add_test(NAME dsv41_fp4_kv_parity COMMAND test_dsv41_fp4_kv_parity)
        set_tests_properties(dsv41_fp4_kv_parity PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_radix_topk_500k tests/test_dsv41_radix_topk_500k.cu)
        target_link_libraries(test_dsv41_radix_topk_500k PRIVATE nefon_core)
        add_test(NAME dsv41_radix_topk_500k COMMAND test_dsv41_radix_topk_500k)
        set_tests_properties(dsv41_radix_topk_500k PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_tp4_allreduce tests/test_dsv41_tp4_allreduce.cu)
        target_link_libraries(test_dsv41_tp4_allreduce PRIVATE nefon_core)
        add_test(NAME dsv41_tp4_allreduce COMMAND test_dsv41_tp4_allreduce)
        set_tests_properties(dsv41_tp4_allreduce PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_paged_kv tests/test_dsv41_paged_kv.cu)
        target_link_libraries(test_dsv41_paged_kv PRIVATE nefon_core)
        add_test(NAME dsv41_paged_kv COMMAND test_dsv41_paged_kv)
        set_tests_properties(dsv41_paged_kv PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_ragged_kernels tests/test_dsv41_ragged_kernels.cu)
        target_link_libraries(test_dsv41_ragged_kernels PRIVATE nefon_core)
        add_test(NAME dsv41_ragged_kernels COMMAND test_dsv41_ragged_kernels)
        set_tests_properties(dsv41_ragged_kernels PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_kernels tests/test_dsv41_kernels.cu)
        target_link_libraries(test_dsv41_kernels PRIVATE nefon_core)
        add_test(NAME dsv41_kernels COMMAND test_dsv41_kernels)
        set_tests_properties(dsv41_kernels PROPERTIES LABELS "gpu;model")

        add_executable(test_dsv41_engine tests/test_dsv41_engine.cu)
        target_link_libraries(test_dsv41_engine PRIVATE nefon_core)
        add_test(NAME dsv41_engine COMMAND test_dsv41_engine)
        set_tests_properties(dsv41_engine PROPERTIES LABELS "gpu;model")

        add_executable(test_dsv41_loop_guard tests/test_dsv41_loop_guard.cpp)
        target_link_libraries(test_dsv41_loop_guard PRIVATE nefon_core)
        add_test(NAME dsv41_loop_guard COMMAND test_dsv41_loop_guard)

        add_executable(test_dsv41_bias_vl tests/test_dsv41_bias_vl.cu)
        target_link_libraries(test_dsv41_bias_vl PRIVATE nefon_core)
        add_test(NAME dsv41_bias_vl COMMAND test_dsv41_bias_vl)
        set_tests_properties(dsv41_bias_vl PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_sampler tests/test_dsv41_sampler.cpp)
        target_link_libraries(test_dsv41_sampler PRIVATE nefon_core)
        add_test(NAME dsv41_sampler COMMAND test_dsv41_sampler)

        add_executable(test_dsv41_sidecar tests/test_dsv41_sidecar.cu)
        target_link_libraries(test_dsv41_sidecar PRIVATE nefon_core)
        add_test(NAME dsv41_sidecar COMMAND test_dsv41_sidecar)
        set_tests_properties(dsv41_sidecar PROPERTIES LABELS "gpu")

        add_executable(test_dsv41_cpu_tp4_cold tests/test_dsv41_cpu_tp4_cold.cu)
        target_link_libraries(test_dsv41_cpu_tp4_cold PRIVATE nefon_core)
        add_test(NAME dsv41_cpu_tp4_cold COMMAND test_dsv41_cpu_tp4_cold)
        set_tests_properties(dsv41_cpu_tp4_cold PROPERTIES LABELS "gpu")

        add_executable(dsv41_dump_h20 tools/dsv41_dump_h20.cu)
        target_link_libraries(dsv41_dump_h20 PRIVATE nefon_core)
    endif()

    # MappedHostExpertStore: zero-copy HugePage host RAM for oversized MoE experts (Task 1).
    add_executable(test_mapped_host_store tests/test_mapped_host_store.cu)
    target_link_libraries(test_mapped_host_store PRIVATE nefon_core)
    add_test(NAME mapped_host_store COMMAND test_mapped_host_store)
    set_tests_properties(mapped_host_store PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_chat tests/test_inkling2_chat.cpp)
    target_link_libraries(test_inkling2_chat PRIVATE nefon_core)
    add_test(NAME inkling2_chat COMMAND test_inkling2_chat)

    add_executable(test_muse_glimmer_chat tests/test_muse_glimmer_chat.cpp)
    target_link_libraries(test_muse_glimmer_chat PRIVATE nefon_core)
    add_test(NAME muse_glimmer_chat COMMAND test_muse_glimmer_chat)

    add_executable(test_whole_symbol_bloom tests/test_whole_symbol_bloom.cpp)
    target_link_libraries(test_whole_symbol_bloom PRIVATE nefon_core)
    add_test(NAME whole_symbol_bloom COMMAND test_whole_symbol_bloom)

    add_executable(test_fixed_frame_controller tests/test_fixed_frame_controller.cpp)
    target_link_libraries(test_fixed_frame_controller PRIVATE nefon_core)
    add_test(NAME fixed_frame_controller COMMAND test_fixed_frame_controller)

    add_executable(test_muse_glimmer_vision tests/test_muse_glimmer_vision.cpp)
    target_link_libraries(test_muse_glimmer_vision PRIVATE nefon_core)
    add_test(NAME muse_glimmer_vision COMMAND test_muse_glimmer_vision)

    add_executable(test_muse_glimmer tests/test_muse_glimmer.cu)
    target_link_libraries(test_muse_glimmer PRIVATE nefon_core)
    add_test(NAME muse_glimmer COMMAND test_muse_glimmer)
    set_tests_properties(muse_glimmer PROPERTIES LABELS "gpu")

    add_executable(test_spinormind_sparse tests/test_spinormind_sparse.cu)
    target_link_libraries(test_spinormind_sparse PRIVATE nefon_core)
    add_test(NAME spinormind_sparse COMMAND test_spinormind_sparse)
    set_tests_properties(spinormind_sparse PROPERTIES LABELS "gpu")

    # A test may only use API that this checkout has. The flags are detected from the
    # headers so the same test files build before and after the change that added
    # the API; checks for a missing feature report SKIP instead of failing.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/prefix_ring_cache.cuh" _nefon_prefix_ring_cuh)
    if(_nefon_prefix_ring_cuh MATCHES "capture_kv_only_boundary")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_KV_ONLY_CAPTURE=1)
    endif()
    if(_nefon_prefix_ring_cuh MATCHES "LeafInfo")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_LEAF_INFO=1)
    endif()

    add_executable(test_fixed_frame_kv tests/test_fixed_frame_kv.cu)
    target_link_libraries(test_fixed_frame_kv PRIVATE nefon_core)
    add_test(NAME fixed_frame_kv COMMAND test_fixed_frame_kv)
    set_tests_properties(fixed_frame_kv PROPERTIES LABELS "gpu")

    add_executable(test_photon_prefix_capture tests/test_photon_prefix_capture.cu)
    target_link_libraries(test_photon_prefix_capture PRIVATE nefon_core)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/hyperfold_config.hpp" _nefon_hyperfold_config_hpp)
    if(_nefon_hyperfold_config_hpp MATCHES "prefix_ring_gib")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PREFIX_RING_GIB=1)
    endif()
    if(_nefon_hyperfold_config_hpp MATCHES "photon_front_exact")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PHOTON_FRONT=1)
    endif()
    if(NEFON_TEST_MODEL_DIR)
        add_test(NAME photon_prefix_capture COMMAND test_photon_prefix_capture ${NEFON_TEST_MODEL_DIR})
        set_tests_properties(photon_prefix_capture PROPERTIES LABELS "gpu;model" TIMEOUT 1800)
    endif()
endif()

option(NEFON_BUILD_TESTS "Build Nefon GPU primitive parity tests" OFF)
if(NEFON_BUILD_TESTS)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_hip_primitives.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(nefon-test-primitives tests/test_hip_primitives.cu)
    target_link_libraries(nefon-test-primitives PRIVATE nefon_core)
    add_test(NAME hip_primitives COMMAND nefon-test-primitives)
    set_tests_properties(hip_primitives PROPERTIES LABELS "gpu")
endif()

include(GNUInstallDirs)
install(TARGETS nefon-serve RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES
    docs/RECIPES.md
    docs/TROUBLESHOOTING.md
    docs/CLIENTS.md
    docs/nefon-serve.service
    DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(PROGRAMS
    scripts/nefon_bench.py
    scripts/nefon_pull.py
    scripts/smoke_clients.py
    scripts/run_ctest_safe.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/nefon/scripts)
