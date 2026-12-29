#include "safetensors_loader.hpp"
#include "arena_allocator.cuh"
#include "hyperfold_config.hpp"

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "json.hpp"

namespace fs = std::filesystem;

namespace hf {

SafetensorsLoader::~SafetensorsLoader() {
    close();
}

void SafetensorsLoader::close() {
    for (int i = 0; i < 2; ++i) {
        if (stage_ev_[i] != nullptr) {
            if (stage_ev_armed_[i]) {
                (void)cudaEventSynchronize(stage_ev_[i]);
                stage_ev_armed_[i] = false;
            }
            (void)cudaEventDestroy(stage_ev_[i]);
            stage_ev_[i] = nullptr;
        }
        if (h_stage_[i] != nullptr) {
            (void)cudaFreeHost(h_stage_[i]);
            h_stage_[i] = nullptr;
        }
    }
    stage_idx_ = 0;
    for (auto& f : files_) {
#if defined(_WIN32)
        hf::win::FileMap fm;
        fm.addr    = f.addr;
        fm.size    = f.size;
        fm.file    = static_cast<HANDLE>(f.win_file);
        fm.mapping = static_cast<HANDLE>(f.win_mapping);
        hf::win::unmap_file(fm);
#else
        if (f.addr != nullptr && f.addr != MAP_FAILED) {
            munmap(f.addr, f.size);
        }
        if (f.fd >= 0) {
            ::close(f.fd);
        }
#endif
    }
    files_.clear();
    tensors_.clear();
}

void SafetensorsLoader::add_file(const std::string& path) {
#if defined(_WIN32)
    hf::win::FileMap fm;
    std::string err;
    if (!hf::win::map_file_read(path, fm, err)) {
        throw std::runtime_error("SafetensorsLoader: " + err);
    }
    int fd = -1;
    size_t fsize = fm.size;
    void* addr = fm.addr;
    if (fsize < 8) {
        hf::win::unmap_file(fm);
        throw std::runtime_error("SafetensorsLoader: invalid file size " + path);
    }
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("SafetensorsLoader: failed to open " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("SafetensorsLoader: invalid file size " + path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("SafetensorsLoader: mmap failed for " + path);
    }
#endif

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, addr, sizeof(uint64_t));
    if (8 + hdr_len > fsize) {
#if defined(_WIN32)
        hf::win::unmap_file(fm);
#else
        munmap(addr, fsize);
        ::close(fd);
#endif
        throw std::runtime_error("SafetensorsLoader: corrupt header length in " + path);
    }

    const char* hdr_ptr = static_cast<const char*>(addr) + 8;
    auto j = nlohmann::json::parse(hdr_ptr, hdr_ptr + hdr_len);
    const size_t data_base = 8 + static_cast<size_t>(hdr_len);

    int fidx = static_cast<int>(files_.size());
#if defined(_WIN32)
    files_.push_back(MappedFile{path, fd, addr, fsize, fm.file, fm.mapping});
#else
    files_.push_back(MappedFile{path, fd, addr, fsize});
#endif

    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& val = it.value();
        TensorInfo info;
        info.name = it.key();
        info.dtype = val.at("dtype").get<std::string>();
        info.shape = val.at("shape").get<std::vector<int64_t>>();
        auto offs = val.at("data_offsets").get<std::vector<size_t>>();
        info.file_idx = fidx;
        info.data_offset = data_base + offs[0];
        info.nbytes = offs[1] - offs[0];
        tensors_.emplace(info.name, std::move(info));
    }
}

void SafetensorsLoader::init_stage() {
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_stage_[i], STAGE_BYTES, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming));
        stage_ev_armed_[i] = false;
    }
    stage_idx_ = 0;
}

void SafetensorsLoader::open_files(const std::vector<std::string>& shard_paths) {
    close();
    if (shard_paths.empty()) {
        throw std::runtime_error("SafetensorsLoader: no shard paths provided");
    }
    for (const auto& p : shard_paths) {
        add_file(p);
    }
    init_stage();
    std::fprintf(stderr, "[Loader] Indexed %zu safetensors files (%zu tensors)\n",
                 files_.size(), tensors_.size());
}

void SafetensorsLoader::open_directory(const std::string& model_dir) {
    close();
    std::vector<std::string> shard_paths;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.ends_with(".safetensors")) {
            shard_paths.push_back(entry.path().string());
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) {
        throw std::runtime_error("SafetensorsLoader: no .safetensors files in " + model_dir);
    }
    for (const auto& p : shard_paths) {
        add_file(p);
    }
    init_stage();
    std::fprintf(stderr, "[Loader] Indexed %zu safetensors files (%zu tensors) from %s\n",
                 files_.size(), tensors_.size(), model_dir.c_str());
}

bool SafetensorsLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo& SafetensorsLoader::get_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("SafetensorsLoader: missing tensor '" + name + "'");
    }
    return it->second;
}

const void* SafetensorsLoader::raw_ptr(const std::string& name) const {
    const auto& info = get_info(name);
    const auto& f = files_[static_cast<size_t>(info.file_idx)];
    return static_cast<const uint8_t*>(f.addr) + info.data_offset;
}

void SafetensorsLoader::copy_to_host(const std::string& name, void* dst, size_t expected_bytes) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    std::memcpy(dst, raw_ptr(name), info.nbytes);
}

void SafetensorsLoader::copy_to_gpu(const std::string& name, void* d_dst, size_t expected_bytes,
                                    cudaStream_t stream) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: GPU size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    const uint8_t* src = static_cast<const uint8_t*>(raw_ptr(name));
    uint8_t* dst = static_cast<uint8_t*>(d_dst);
    size_t remaining = info.nbytes;
    size_t off = 0;
    while (remaining > 0) {
        const int idx = stage_idx_;
        stage_idx_ ^= 1;
        if (stage_ev_armed_[idx]) {
            HF_CUDA_CHECK(cudaEventSynchronize(stage_ev_[idx]));
            stage_ev_armed_[idx] = false;
        }
        size_t chunk = std::min(remaining, STAGE_BYTES);
        std::memcpy(h_stage_[idx], src + off, chunk);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + off, h_stage_[idx], chunk, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaEventRecord(stage_ev_[idx], stream));
        stage_ev_armed_[idx] = true;
        off += chunk;
        remaining -= chunk;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void SafetensorsLoader::load_ngram_shards_to_host(int16_t* dst_base, size_t dst_bytes) const {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    size_t total_copied = 0;
    for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
        std::string key = pfx + std::to_string(s) + ".trellis";
        const auto& info = get_info(key);
        if (total_copied + info.nbytes > dst_bytes) {
            throw std::runtime_error("SafetensorsLoader: ngram_table HugePage buffer too small");
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst_base) + total_copied, raw_ptr(key), info.nbytes);
        total_copied += info.nbytes;
    }
    std::fprintf(stderr, "[Loader] Loaded 128 EXL3-4bpw ngram shards (%.2f GiB) into 2MB HugePages\n",
                 double(total_copied) / double(1ULL << 30));
}

std::vector<SafetensorsLoader::NgramShardLocation> SafetensorsLoader::get_ngram_shard_locations() const {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    std::vector<NgramShardLocation> out;
    out.reserve(ModelConfig::PLE_NGRAM_SHARDS);
    for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
        std::string key = pfx + std::to_string(s) + ".trellis";
        const auto& info = get_info(key);
        NgramShardLocation loc;
        loc.path        = files_[static_cast<size_t>(info.file_idx)].path;
        loc.file_offset = info.data_offset;
        loc.nbytes      = info.nbytes;
        out.push_back(std::move(loc));
    }
    return out;
}

} // namespace hf
