#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

struct TensorInfo {
    std::string name;
    std::string dtype; // "F16", "BF16", "F32", "I16", "I32", "I64", "U8"
    std::vector<int64_t> shape;
    int file_idx = -1;
    size_t data_offset = 0; // absolute byte offset inside file
    size_t nbytes = 0;
};

// Pure C++20 zero-repack safetensors reader supporting multi-shard directories.
// Uses POSIX mmap + reusable pinned staging buffer to load directly into GPU/HugePage arenas.
class SafetensorsLoader {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader();

    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;

    // Index all model-*.safetensors and optional ngram_embedding.safetensors in `model_dir`.
    void open_directory(const std::string& model_dir);
    void open_files(const std::vector<std::string>& paths);
    void close();

    bool has_tensor(const std::string& name) const;
    const TensorInfo& get_info(const std::string& name) const;
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

    // Zero-copy pointer into mmap'd file (valid until close()).
    const void* raw_ptr(const std::string& name) const;

    // Copy raw bytes to host memory (HugePage or CPU).
    void copy_to_host(const std::string& name, void* dst, size_t expected_bytes = 0) const;

    // Copy raw bytes directly to GPU memory using pinned staging buffer (no host RAM spike).
    void copy_to_gpu(const std::string& name, void* d_dst, size_t expected_bytes = 0,
                     cudaStream_t stream = nullptr) const;

    // Load all 128 ngram_embedding trellis shards contiguously into HugePage host slab.
    void load_ngram_shards_to_host(int16_t* dst_base, size_t dst_bytes) const;

    struct NgramShardLocation {
        std::string path;
        size_t file_offset = 0;
        size_t nbytes = 0;
    };
    // Return file path + offset + byte size of all 128 ngram_embedding shards for direct mmap.
    std::vector<NgramShardLocation> get_ngram_shard_locations() const;

private:
    struct MappedFile {
        std::string path;
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
        void* win_mapping = nullptr;
#endif
    };

    void add_file(const std::string& path);
    void init_stage();

    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    void* h_stage_[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev_[2] = {nullptr, nullptr};
    mutable bool stage_ev_armed_[2] = {false, false};
    mutable int stage_idx_ = 0;
    static constexpr size_t STAGE_BYTES = 32ULL << 20; // 32 MiB pinned bounce buffer (x2 double-buffered)
};

} // namespace hf
