#include "dsv41_weights.cuh"
#include "kernel_contract.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <numeric>
#include <stdexcept>

#include "json.hpp"
#include "ple_async_io.hpp"

namespace fs = std::filesystem;

namespace hf {
namespace dsv41 {

namespace {

inline float bf16_bits_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            // subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

void copy_raw_h2d(const void* src, void* dst, size_t bytes, void* bounce, size_t bounce_cap, cudaStream_t s) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = std::min(bytes - off, bounce_cap);
        std::memcpy(bounce, p + off, chunk);
        HF_CUDA_CHECK(cudaMemcpyAsync(d + off, bounce, chunk, cudaMemcpyHostToDevice, s));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        off += chunk;
    }
}

void* upload_raw_tensor(
    const SafetensorsLoader& st, const std::string& name, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s, size_t expected_bytes = 0
) {
    const auto& info = st.get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("Dsv41Weights: tensor '" + name + "' nbytes=" + std::to_string(info.nbytes) +
                                 " expected=" + std::to_string(expected_bytes));
    }
    void* d = arena.alloc(info.nbytes, name.c_str(), 256);
    copy_raw_h2d(st.raw_ptr(name), d, info.nbytes, bounce, bounce_cap, s);
    return d;
}

float* upload_as_f32(
    const SafetensorsLoader& st, const std::string& name, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s
) {
    const auto& info = st.get_info(name);
    size_t n = 1;
    for (int64_t dim : info.shape) n *= static_cast<size_t>(dim);
    std::vector<float> tmp(n);
    const void* raw = st.raw_ptr(name);
    if (info.dtype == "F32") {
        std::memcpy(tmp.data(), raw, n * sizeof(float));
    } else if (info.dtype == "BF16") {
        const uint16_t* u = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_bits_to_f32(u[i]);
    } else if (info.dtype == "F16") {
        const uint16_t* u = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) tmp[i] = fp16_bits_to_f32(u[i]);
    } else {
        throw std::runtime_error("Dsv41Weights: unsupported dtype '" + info.dtype + "' for F32 promotion: " + name);
    }
    float* d = arena.alloc_typed<float>(n, name.c_str(), 256);
    copy_raw_h2d(tmp.data(), d, n * sizeof(float), bounce, bounce_cap, s);
    return d;
}

Exl3Linear upload_exl3_linear(
    const SafetensorsLoader& st, const std::string& prefix, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s, int in_feat, int out_feat
) {
    Exl3Linear w;
    const auto& tinfo = st.get_info(prefix + ".trellis");
    if (tinfo.shape.size() != 3) {
        throw std::runtime_error("Dsv41Weights: expected 3D trellis for " + prefix);
    }
    const int bits = dsv41_bits_from_last_dim(tinfo.shape[2]);
    if (tinfo.shape[0] * 16 != in_feat || tinfo.shape[1] * 16 != out_feat) {
        throw std::runtime_error("Dsv41Weights: shape mismatch for " + prefix);
    }
    const uint32_t mul1 = *static_cast<const uint32_t*>(st.raw_ptr(prefix + ".mul1"));
    if (mul1 != 0x83DCD12Du) {
        throw std::runtime_error("Dsv41Weights: unsupported mul1 codebook in " + prefix);
    }
    w.trellis = static_cast<const uint16_t*>(upload_raw_tensor(st, prefix + ".trellis", arena, bounce, bounce_cap, s));
    w.suh     = static_cast<const half*>(upload_raw_tensor(st, prefix + ".suh", arena, bounce, bounce_cap, s,
                                                           static_cast<size_t>(in_feat) * sizeof(half)));
    w.svh     = static_cast<const half*>(upload_raw_tensor(st, prefix + ".svh", arena, bounce, bounce_cap, s,
                                                           static_cast<size_t>(out_feat) * sizeof(half)));
    w.in_features = in_feat;
    w.out_features = out_feat;
    w.bits = bits;
    return w;
}

void copy_expert_blob(const SafetensorsLoader& st, const std::string& exp_pfx,
                      const Dsv41ExpertBlobLayout& lay, uint8_t* dst) {
    auto cp = [&](const std::string& suffix, size_t off, size_t bytes) {
        const auto& info = st.get_info(exp_pfx + suffix);
        if (info.nbytes != bytes) {
            throw std::runtime_error("Dsv41Weights: expert tensor size mismatch " + exp_pfx + suffix);
        }
        std::memcpy(dst + off, st.raw_ptr(exp_pfx + suffix), bytes);
    };
    cp(".w1.trellis", lay.off_w1_tr,  lay.w1_tr_bytes);
    cp(".w3.trellis", lay.off_w3_tr,  lay.w3_tr_bytes);
    cp(".w2.trellis", lay.off_w2_tr,  lay.w2_tr_bytes);
    cp(".w1.suh",     lay.off_w1_suh, lay.suh_in_bytes);
    cp(".w1.svh",     lay.off_w1_svh, lay.svh_inter_bytes);
    cp(".w3.suh",     lay.off_w3_suh, lay.suh_in_bytes);
    cp(".w3.svh",     lay.off_w3_svh, lay.svh_inter_bytes);
    cp(".w2.suh",     lay.off_w2_suh, lay.suh_inter_bytes);
    cp(".w2.svh",     lay.off_w2_svh, lay.svh_out_bytes);
}

Exl3Linear upload_exl3_linear_slice(
    const SafetensorsLoader& st, const std::string& prefix, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s,
    int full_in, int full_out, int in_beg, int in_len, int out_beg, int out_len
) {
    if (in_beg == 0 && in_len == full_in && out_beg == 0 && out_len == full_out) {
        return upload_exl3_linear(st, prefix, arena, bounce, bounce_cap, s, full_in, full_out);
    }
    Exl3Linear w;
    const auto& tinfo = st.get_info(prefix + ".trellis");
    const int bits = dsv41_bits_from_last_dim(tinfo.shape[2]);
    if (tinfo.shape[0] * 16 != full_in || tinfo.shape[1] * 16 != full_out) {
        throw std::runtime_error("Dsv41Weights: slice shape mismatch for " + prefix);
    }
    const size_t tile_bytes = static_cast<size_t>(tinfo.shape[2]) * sizeof(uint16_t);
    const size_t nt_full = static_cast<size_t>(full_out / 16);
    const size_t kt0 = static_cast<size_t>(in_beg / 16);
    const size_t kt_len = static_cast<size_t>(in_len / 16);
    const size_t nt0 = static_cast<size_t>(out_beg / 16);
    const size_t nt_len = static_cast<size_t>(out_len / 16);
    const size_t tr_bytes = kt_len * nt_len * tile_bytes;

    const uint8_t* raw_tr = static_cast<const uint8_t*>(st.raw_ptr(prefix + ".trellis"));
    void* d_tr = arena.alloc(tr_bytes, (prefix + ".trellis").c_str(), 256);
    if (nt0 == 0 && nt_len == nt_full) {
        copy_raw_h2d(raw_tr + kt0 * nt_full * tile_bytes, d_tr, tr_bytes, bounce, bounce_cap, s);
    } else {
        std::vector<uint8_t> tmp(tr_bytes);
        const size_t row_src = nt_full * tile_bytes;
        const size_t row_dst = nt_len * tile_bytes;
        for (size_t kt = 0; kt < kt_len; ++kt) {
            std::memcpy(tmp.data() + kt * row_dst, raw_tr + (kt0 + kt) * row_src + nt0 * tile_bytes, row_dst);
        }
        copy_raw_h2d(tmp.data(), d_tr, tr_bytes, bounce, bounce_cap, s);
    }
    const size_t suh_bytes = static_cast<size_t>(in_len) * sizeof(uint16_t);
    const size_t svh_bytes = static_cast<size_t>(out_len) * sizeof(uint16_t);
    void* d_suh = arena.alloc(suh_bytes, (prefix + ".suh").c_str(), 256);
    void* d_svh = arena.alloc(svh_bytes, (prefix + ".svh").c_str(), 256);
    copy_raw_h2d(static_cast<const uint8_t*>(st.raw_ptr(prefix + ".suh")) + static_cast<size_t>(in_beg) * 2,
                 d_suh, suh_bytes, bounce, bounce_cap, s);
    copy_raw_h2d(static_cast<const uint8_t*>(st.raw_ptr(prefix + ".svh")) + static_cast<size_t>(out_beg) * 2,
                 d_svh, svh_bytes, bounce, bounce_cap, s);
    w.trellis = static_cast<const uint16_t*>(d_tr);
    w.suh = static_cast<const half*>(d_suh);
    w.svh = static_cast<const half*>(d_svh);
    w.in_features = in_len;
    w.out_features = out_len;
    w.bits = bits;
    return w;
}

void copy_expert_blob_slice(
    const SafetensorsLoader& st, const std::string& exp_pfx,
    int full_in, int full_inter, int inter_beg, int inter_len,
    const Dsv41ExpertBlobLayout& lay, uint8_t* dst
) {
    auto cp_col_tr = [&](const std::string& suffix, size_t off) {
        const auto& info = st.get_info(exp_pfx + suffix);
        const size_t tile_b = static_cast<size_t>(info.shape[2]) * 2;
        const size_t kt_len = static_cast<size_t>(full_in / 16);
        const size_t nt_full = static_cast<size_t>(full_inter / 16);
        const size_t nt0 = static_cast<size_t>(inter_beg / 16);
        const size_t nt_len = static_cast<size_t>(inter_len / 16);
        const uint8_t* src = static_cast<const uint8_t*>(st.raw_ptr(exp_pfx + suffix));
        uint8_t* d = dst + off;
        const size_t row_s = nt_full * tile_b;
        const size_t row_d = nt_len * tile_b;
        for (size_t kt = 0; kt < kt_len; ++kt) {
            std::memcpy(d + kt * row_d, src + kt * row_s + nt0 * tile_b, row_d);
        }
    };
    cp_col_tr(".w1.trellis", lay.off_w1_tr);
    cp_col_tr(".w3.trellis", lay.off_w3_tr);
    {
        const auto& info = st.get_info(exp_pfx + ".w2.trellis");
        const size_t tile_b = static_cast<size_t>(info.shape[2]) * 2;
        const size_t nt_full = static_cast<size_t>(full_in / 16);
        const size_t kt0 = static_cast<size_t>(inter_beg / 16);
        const uint8_t* src = static_cast<const uint8_t*>(st.raw_ptr(exp_pfx + ".w2.trellis"));
        std::memcpy(dst + lay.off_w2_tr, src + kt0 * nt_full * tile_b, lay.w2_tr_bytes);
    }
    std::memcpy(dst + lay.off_w1_suh, st.raw_ptr(exp_pfx + ".w1.suh"), lay.suh_in_bytes);
    std::memcpy(dst + lay.off_w1_svh, static_cast<const uint8_t*>(st.raw_ptr(exp_pfx + ".w1.svh")) + static_cast<size_t>(inter_beg) * 2, lay.svh_inter_bytes);
    std::memcpy(dst + lay.off_w3_suh, st.raw_ptr(exp_pfx + ".w3.suh"), lay.suh_in_bytes);
    std::memcpy(dst + lay.off_w3_svh, static_cast<const uint8_t*>(st.raw_ptr(exp_pfx + ".w3.svh")) + static_cast<size_t>(inter_beg) * 2, lay.svh_inter_bytes);
    std::memcpy(dst + lay.off_w2_suh, static_cast<const uint8_t*>(st.raw_ptr(exp_pfx + ".w2.suh")) + static_cast<size_t>(inter_beg) * 2, lay.suh_inter_bytes);
    std::memcpy(dst + lay.off_w2_svh, st.raw_ptr(exp_pfx + ".w2.svh"), lay.svh_out_bytes);
}

void* upload_raw_slice(
    const SafetensorsLoader& st, const std::string& name, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s, size_t byte_off, size_t nbytes
) {
    void* d = arena.alloc(nbytes, name.c_str(), 256);
    copy_raw_h2d(static_cast<const uint8_t*>(st.raw_ptr(name)) + byte_off, d, nbytes, bounce, bounce_cap, s);
    return d;
}

float* upload_as_f32_slice(
    const SafetensorsLoader& st, const std::string& name, StaticGpuArena& arena,
    void* bounce, size_t bounce_cap, cudaStream_t s, size_t elem_off, size_t n
) {
    const auto& info = st.get_info(name);
    std::vector<float> tmp(n);
    const void* raw = st.raw_ptr(name);
    if (info.dtype == "F32") {
        std::memcpy(tmp.data(), static_cast<const float*>(raw) + elem_off, n * sizeof(float));
    } else if (info.dtype == "BF16") {
        const uint16_t* u = static_cast<const uint16_t*>(raw) + elem_off;
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_bits_to_f32(u[i]);
    } else {
        const uint16_t* u = static_cast<const uint16_t*>(raw) + elem_off;
        for (size_t i = 0; i < n; ++i) tmp[i] = fp16_bits_to_f32(u[i]);
    }
    float* d = arena.alloc_typed<float>(n, name.c_str(), 256);
    copy_raw_h2d(tmp.data(), d, n * sizeof(float), bounce, bounce_cap, s);
    return d;
}


} // namespace

// ============================================================================
// Engram Bounded Clock Row Cache & Multi-Threaded pread Reader
// ============================================================================

void Dsv41EngramRowCache::init(size_t capacity_rows) {
    cap_ = capacity_rows;
    hand_ = 0;
    map_.clear();
    keys_.clear();
    ref_.clear();
    blocks_.clear();
    if (cap_ > 0) {
        map_.reserve(std::min<size_t>(cap_, 1ULL << 20));
    }
}

const uint8_t* Dsv41EngramRowCache::find(uint64_t key) {
    auto it = map_.find(key);
    if (it == map_.end()) return nullptr;
    ref_[it->second] = 1;
    return slot_ptr(it->second);
}

uint8_t* Dsv41EngramRowCache::put(uint64_t key) {
    if (cap_ == 0) return nullptr;
    auto it = map_.find(key);
    if (it != map_.end()) {
        ref_[it->second] = 1;
        return slot_ptr(it->second);
    }
    uint32_t s = 0;
    if (keys_.size() < cap_) {
        s = static_cast<uint32_t>(keys_.size());
        if ((s % kBlockRows) == 0) {
            blocks_.emplace_back(new uint8_t[static_cast<size_t>(kBlockRows) * kRowBytes]);
        }
        keys_.push_back(key);
        ref_.push_back(1);
    } else {
        while (ref_[hand_]) {
            ref_[hand_] = 0;
            hand_ = (hand_ + 1) % static_cast<uint32_t>(cap_);
        }
        s = hand_;
        hand_ = (hand_ + 1) % static_cast<uint32_t>(cap_);
        map_.erase(keys_[s]);
        keys_[s] = key;
        ref_[s] = 1;
    }
    map_.emplace(key, s);
    return slot_ptr(s);
}

Dsv41EngramReader::~Dsv41EngramReader() {
    close();
}

void Dsv41EngramReader::parse_safetensors_engram_file(
    const std::string& path, int layer_id, LayerFileMeta& out
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Dsv41EngramReader: cannot open " + path);
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ULL << 20)) {
        ::close(fd);
        throw std::runtime_error("Dsv41EngramReader: invalid header in " + path);
    }
    std::string hdr_str(hdr_len, '\0');
    size_t read_off = 0;
    while (read_off < hdr_len) {
        ssize_t n = ::pread(fd, hdr_str.data() + read_off, hdr_len - read_off, static_cast<off_t>(8 + read_off));
        if (n <= 0) {
            ::close(fd);
            throw std::runtime_error("Dsv41EngramReader: short read header in " + path);
        }
        read_off += static_cast<size_t>(n);
    }
    ::close(fd);

    auto j = nlohmann::json::parse(hdr_str);
    const size_t data_base = 8 + static_cast<size_t>(hdr_len);
    const std::string kw = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string ks = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    if (!j.contains(kw) || !j.contains(ks)) {
        throw std::runtime_error("Dsv41EngramReader: missing " + kw + " in " + path);
    }
    auto off_w = j.at(kw).at("data_offsets").get<std::vector<size_t>>();
    auto off_s = j.at(ks).at("data_offsets").get<std::vector<size_t>>();
    auto sh_w = j.at(kw).at("shape").get<std::vector<int64_t>>();
    out.path = path;
    out.codes_offset = data_base + off_w[0];
    out.scales_offset = data_base + off_s[0];
    out.num_rows = sh_w.at(0);
}

void Dsv41EngramReader::open(const std::string& model_dir, const Dsv41Config& cfg,
                             int io_threads, size_t cache_rows) {
    close();
    const fs::path eng_dir = fs::path(model_dir) / "engram";
    if (!fs::exists(eng_dir)) {
        throw std::runtime_error("Dsv41EngramReader: missing directory " + eng_dir.string());
    }
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(eng_dir)) {
        if (entry.is_regular_file() && entry.path().filename().string().ends_with(".safetensors")) {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.size() < 2 || cfg.engram_layer_ids.size() < 2) {
        throw std::runtime_error("Dsv41EngramReader: expected 2 engram safetensors files and 2 engram layers");
    }

    // Match layer_ids[0..1] to whichever file contains each tensor header
    bool found[2] = {false, false};
    for (const auto& fpath : files) {
        int fd = ::open(fpath.c_str(), O_RDONLY);
        if (fd < 0) continue;
        uint64_t hlen = 0;
        if (::pread(fd, &hlen, 8, 0) == 8 && hlen > 0 && hlen < (64ULL << 20)) {
            std::string hs(hlen, '\0');
            if (::pread(fd, hs.data(), hlen, 8) == static_cast<ssize_t>(hlen)) {
                for (int li = 0; li < 2; ++li) {
                    const std::string needle = "layers." + std::to_string(cfg.engram_layer_ids[li]) + ".engram.embed.weight";
                    if (hs.find(needle) != std::string::npos) {
                        parse_safetensors_engram_file(fpath, cfg.engram_layer_ids[li], layer_files_[li]);
                        found[li] = true;
                    }
                }
            }
        }
        ::close(fd);
    }
    if (!found[0] || !found[1]) {
        throw std::runtime_error("Dsv41EngramReader: failed to locate both Engram layer tables in " + eng_dir.string());
    }

    // Cache tiny ~2.86 GiB/layer FP8 Engram scales in RAM when ample host memory is available,
    // cutting random NVMe pread() IOPS in half on every Engram cache miss (100% bit-exact).
    for (int i = 0; i < 2; ++i) scales_ram_[i].clear();
    if (std::getenv("NEFON_DSV41_ENGRAM_NO_SCALE_RAM") == nullptr) {
        size_t mem_avail_bytes = 0;
        {
            std::ifstream mf("/proc/meminfo");
            std::string k; size_t v = 0;
            while (mf >> k >> v) {
                if (k == "MemAvailable:") { mem_avail_bytes = v * 1024ULL; break; }
                std::string rest; std::getline(mf, rest);
            }
        }
        const size_t need_scales = static_cast<size_t>(layer_files_[0].num_rows + layer_files_[1].num_rows) * 8ULL;
        if (need_scales > 0 && mem_avail_bytes > need_scales + (24ULL << 30)) {
            std::thread st_ths[2];
            std::atomic<bool> ok{true};
            for (int i = 0; i < 2; ++i) {
                st_ths[i] = std::thread([&, i]() {
                    const size_t sb = static_cast<size_t>(layer_files_[i].num_rows) * 8ULL;
                    int fd = ::open(layer_files_[i].path.c_str(), O_RDONLY);
                    if (fd < 0) { ok.store(false); return; }
                    try {
                        scales_ram_[i].resize(sb);
                    } catch (...) {
                        ::close(fd); ok.store(false); return;
                    }
                    size_t done = 0;
                    while (done < sb) {
                        const size_t chunk = std::min<size_t>(sb - done, 16ULL << 20);
                        ssize_t n = ::pread(fd, scales_ram_[i].data() + done, chunk,
                                            static_cast<off_t>(layer_files_[i].scales_offset + done));
                        if (n <= 0) { ok.store(false); break; }
                        done += static_cast<size_t>(n);
                    }
                    ::close(fd);
                });
            }
            st_ths[0].join();
            st_ths[1].join();
            if (!ok.load()) {
                for (int i = 0; i < 2; ++i) { scales_ram_[i].clear(); scales_ram_[i].shrink_to_fit(); }
            }
        }
    }

    if (const char* ec = std::getenv("NEFON_DSV41_ENGRAM_CACHE_ROWS")) {
        long long r = std::atoll(ec);
        if (r >= 0) cache_rows = static_cast<size_t>(r);
    }
    io_uring_want_ = true;
    if (const char* eu = std::getenv("NEFON_DSV41_ENGRAM_IO_URING"); eu && eu[0] == '0') {
        io_uring_want_ = false;
    }
    sort_misses_ = true;
    if (const char* es = std::getenv("NEFON_DSV41_ENGRAM_SORT"); es && es[0] == '0') {
        sort_misses_ = false;
    }
    chunk_max_ = 128;
    if (const char* eck = std::getenv("NEFON_DSV41_ENGRAM_CHUNK"); eck && eck[0] != '\0') {
        chunk_max_ = std::clamp(std::atoi(eck), 8, 256);
    }
    cache_total_cap_ = cache_rows;
    const size_t per_shard = (cache_rows == 0) ? 0 : ((cache_rows + kCacheShards - 1) / kCacheShards);
    for (int sh = 0; sh < kCacheShards; ++sh) {
        cache_shards_[sh].init(per_shard);
    }
    stop_ = false;
    io_uring_active_.store(false, std::memory_order_relaxed);
    ready_workers_.store(0, std::memory_order_relaxed);
    if (const char* et = std::getenv("NEFON_DSV41_ENGRAM_THREADS")) {
        int t = std::atoi(et);
        if (t >= 1 && t <= 128) io_threads = t;
    }
    const int nth = std::max(1, io_threads);
    for (int i = 0; i < nth; ++i) {
        workers_.emplace_back(&Dsv41EngramReader::worker_loop, this, i);
    }
    {
        std::unique_lock<std::mutex> lk(q_mu_);
        q_cv_.wait(lk, [&] { return ready_workers_.load(std::memory_order_acquire) >= nth; });
    }
    open_ = true;
}

void Dsv41EngramReader::close() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_ = true;
        }
        q_cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }
    queue_.clear();
    for (int sh = 0; sh < kCacheShards; ++sh) cache_shards_[sh].init(0);
    cache_total_cap_ = 0;
    io_uring_active_.store(false, std::memory_order_relaxed);
    ready_workers_.store(0, std::memory_order_relaxed);
    for (int i = 0; i < 2; ++i) { scales_ram_[i].clear(); scales_ram_[i].shrink_to_fit(); }
    open_ = false;
}

void Dsv41EngramReader::worker_loop(int /*worker_id*/) {
    int fds[2] = {-1, -1};
    for (int i = 0; i < 2; ++i) {
        fds[i] = ::open(layer_files_[i].path.c_str(), O_RDONLY);
#ifdef POSIX_FADV_RANDOM
        if (fds[i] >= 0) ::posix_fadvise(fds[i], 0, 0, POSIX_FADV_RANDOM);
#endif
    }
#if defined(NEFON_HAS_LINUX_IO_URING)
    hf::LinuxIoUringRing ring;
    bool use_ring = false;
    if (io_uring_want_ && ring.init(256)) {
        use_ring = true;
        io_uring_active_.store(true, std::memory_order_relaxed);
    }
#else
    constexpr bool use_ring = false;
#endif
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        ready_workers_.fetch_add(1, std::memory_order_release);
    }
    q_cv_.notify_all();

    auto pread_full = [](int fd, uint8_t* dst, size_t len, off_t off) -> bool {
        if (fd < 0) return false;
        size_t got = 0;
        while (got < len) {
            ssize_t r = ::pread(fd, dst + got, len - got, off + static_cast<off_t>(got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<size_t>(r);
        }
        return true;
    };

    constexpr int kMaxChunk = 256;
    hf::PleReadOp ops[kMaxChunk * 2];
    uint8_t row_ok[kMaxChunk];
    uint16_t shard_bkt[kCacheShards][kMaxChunk];
    uint16_t shard_cnt[kCacheShards];

    while (true) {
        std::shared_ptr<Dsv41EngramBatch> bp;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) break;
            bp = std::move(queue_.front());
            queue_.pop_front();
        }
        if (!bp) continue;
        auto& b = *bp;
        const int li = b.layer_idx;
        const auto& meta = layer_files_[li];
        const bool have_scales_ram = !scales_ram_[li].empty();
        const int n_misses = static_cast<int>(b.misses.size());
        const int csz = std::clamp(b.chunk_size, 1, kMaxChunk);

        while (true) {
            const int start = b.next_miss.fetch_add(csz, std::memory_order_relaxed);
            if (start >= n_misses) break;
            const int end = std::min(start + csz, n_misses);
            const int cnt = end - start;

            int n_ops = 0;
            for (int k = 0; k < cnt; ++k) {
                const auto& t = b.misses[start + k];
                uint8_t* dst_c = b.dst_codes + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kCodeBytes;
                uint8_t* dst_s = b.dst_scales + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kScaleBytes;
                if (fds[li] < 0 || t.row_id < 0 || t.row_id >= meta.num_rows) {
                    std::memset(dst_c, 0, Dsv41EngramRowCache::kCodeBytes);
                    std::memset(dst_s, 127, Dsv41EngramRowCache::kScaleBytes);
                    row_ok[k] = 0;
                    continue;
                }
                row_ok[k] = 1;
                if (use_ring) {
                    hf::PleReadOp op_c{};
                    op_c.fd = fds[li];
                    op_c.offset = meta.codes_offset + static_cast<uint64_t>(t.row_id) * 256ULL;
                    op_c.dst = dst_c;
                    op_c.len = 256u;
                    ops[n_ops++] = op_c;
                    if (!have_scales_ram) {
                        hf::PleReadOp op_s{};
                        op_s.fd = fds[li];
                        op_s.offset = meta.scales_offset + static_cast<uint64_t>(t.row_id) * 8ULL;
                        op_s.dst = dst_s;
                        op_s.len = 8u;
                        ops[n_ops++] = op_s;
                    }
                }
            }

            bool batch_io_ok = false;
#if defined(NEFON_HAS_LINUX_IO_URING)
            if (use_ring && n_ops > 0) {
                try {
                    ring.read_batch(ops, static_cast<size_t>(n_ops));
                    batch_io_ok = true;
                } catch (...) {
                    batch_io_ok = false;
                }
            }
#endif
            if (!batch_io_ok) {
                for (int k = 0; k < cnt; ++k) {
                    if (!row_ok[k]) continue;
                    const auto& t = b.misses[start + k];
                    uint8_t* dst_c = b.dst_codes + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kCodeBytes;
                    uint8_t* dst_s = b.dst_scales + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kScaleBytes;
                    const off_t off_c = static_cast<off_t>(meta.codes_offset + static_cast<size_t>(t.row_id) * 256ULL);
                    const off_t off_s = static_cast<off_t>(meta.scales_offset + static_cast<size_t>(t.row_id) * 8ULL);
                    const bool ok_c = pread_full(fds[li], dst_c, 256, off_c);
                    const bool ok_s = have_scales_ram ? true : pread_full(fds[li], dst_s, 8, off_s);
                    if (!ok_c || !ok_s) {
                        std::memset(dst_c, 0, Dsv41EngramRowCache::kCodeBytes);
                        std::memset(dst_s, 127, Dsv41EngramRowCache::kScaleBytes);
                        row_ok[k] = 0;
                    }
                }
            }

            if (have_scales_ram) {
                const uint8_t* sram = scales_ram_[li].data();
                for (int k = 0; k < cnt; ++k) {
                    if (!row_ok[k]) continue;
                    const auto& t = b.misses[start + k];
                    uint8_t* dst_s = b.dst_scales + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kScaleBytes;
                    std::memcpy(dst_s, sram + static_cast<size_t>(t.row_id) * 8ULL, 8ULL);
                }
            }

            if (cache_total_cap_ > 0) {
                std::memset(shard_cnt, 0, sizeof(shard_cnt));
                for (int k = 0; k < cnt; ++k) {
                    if (!row_ok[k]) continue;
                    const uint32_t sh = shard_of(b.misses[start + k].key);
                    shard_bkt[sh][shard_cnt[sh]++] = static_cast<uint16_t>(k);
                }
                for (int sh = 0; sh < kCacheShards; ++sh) {
                    const uint16_t sc = shard_cnt[sh];
                    if (sc == 0) continue;
                    std::lock_guard<std::mutex> clk(cache_mu_[sh]);
                    auto& shard = cache_shards_[sh];
                    for (uint16_t j = 0; j < sc; ++j) {
                        const auto& t = b.misses[start + shard_bkt[sh][j]];
                        if (uint8_t* slot = shard.put(t.key)) {
                            const uint8_t* dst_c = b.dst_codes + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kCodeBytes;
                            const uint8_t* dst_s = b.dst_scales + static_cast<size_t>(t.dst_idx) * Dsv41EngramRowCache::kScaleBytes;
                            std::memcpy(slot, dst_c, Dsv41EngramRowCache::kCodeBytes);
                            std::memcpy(slot + Dsv41EngramRowCache::kCodeBytes, dst_s, Dsv41EngramRowCache::kScaleBytes);
                        }
                    }
                }
            }

            if (b.remaining.fetch_sub(cnt, std::memory_order_acq_rel) == cnt) {
                std::lock_guard<std::mutex> mlk(b.mu);
                b.cv.notify_all();
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (fds[i] >= 0) ::close(fds[i]);
    }
}

std::shared_ptr<Dsv41EngramBatch> Dsv41EngramReader::submit_rows(
    int engram_idx, const int64_t* row_ids, int n_rows,
    uint8_t* dst_codes, uint8_t* dst_scales
) {
    auto b = std::make_shared<Dsv41EngramBatch>();
    b->layer_idx = engram_idx;
    b->n_rows = n_rows;
    b->dst_codes = dst_codes;
    b->dst_scales = dst_scales;
    if (!open_ || n_rows <= 0) return b;

    // Generation-tagged flat hash table (zero per-node mallocs, zero per-call memset!)
    struct DedupSlot { uint64_t key = 0; int32_t idx = -1; uint32_t gen = 0; };
    struct DedupTable {
        std::vector<DedupSlot> slots;
        uint32_t gen = 0;
        void reset(size_t need_entries) {
            size_t want = 64;
            while (want < need_entries * 2) want <<= 1;
            if (slots.size() < want) {
                slots.assign(want, DedupSlot{});
                gen = 1;
            } else if (++gen == 0) {
                for (auto& s : slots) s.gen = 0;
                gen = 1;
            }
        }
        int32_t find_or_insert(uint64_t key, int32_t idx) noexcept {
            const size_t mask = slots.size() - 1;
            uint64_t h = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
            size_t p = static_cast<size_t>(h ^ (h >> 33)) & mask;
            while (slots[p].gen == gen) {
                if (slots[p].key == key) return slots[p].idx;
                p = (p + 1) & mask;
            }
            slots[p].key = key;
            slots[p].idx = idx;
            slots[p].gen = gen;
            return -1;
        }
    };
    thread_local DedupTable tl_dedup;
    thread_local std::vector<Dsv41EngramBatch::Task> tl_shard_tasks[kCacheShards];

    const uint64_t layer_tag = static_cast<uint64_t>(engram_idx) << 62;
    tl_dedup.reset(static_cast<size_t>(n_rows));

    if (cache_total_cap_ == 0) {
        b->misses.reserve(static_cast<size_t>(n_rows));
        for (int i = 0; i < n_rows; ++i) {
            const int64_t r = row_ids[i];
            const uint64_t key = layer_tag | static_cast<uint64_t>(r);
            const int32_t prev = tl_dedup.find_or_insert(key, i);
            if (prev >= 0) {
                b->dups.emplace_back(i, prev);
            } else {
                b->misses.push_back({i, r, key});
            }
        }
    } else {
        for (int sh = 0; sh < kCacheShards; ++sh) tl_shard_tasks[sh].clear();
        for (int i = 0; i < n_rows; ++i) {
            const int64_t r = row_ids[i];
            const uint64_t key = layer_tag | static_cast<uint64_t>(r);
            const int32_t prev = tl_dedup.find_or_insert(key, i);
            if (prev >= 0) {
                b->dups.emplace_back(i, prev);
            } else {
                tl_shard_tasks[shard_of(key)].push_back({i, r, key});
            }
        }
        for (int sh = 0; sh < kCacheShards; ++sh) {
            const auto& tasks = tl_shard_tasks[sh];
            if (tasks.empty()) continue;
            std::lock_guard<std::mutex> clk(cache_mu_[sh]);
            auto& shard = cache_shards_[sh];
            for (const auto& t : tasks) {
                if (const uint8_t* cached = shard.find(t.key)) {
                    std::memcpy(dst_codes + static_cast<size_t>(t.dst_idx) * 256ULL, cached, 256ULL);
                    std::memcpy(dst_scales + static_cast<size_t>(t.dst_idx) * 8ULL, cached + 256ULL, 8ULL);
                } else {
                    b->misses.push_back(t);
                }
            }
        }
    }

    if (!b->misses.empty()) {
        if (sort_misses_ && b->misses.size() >= 1024) {
            // O(N) 2-pass LSD radix sort by 4 KiB page index (row_id >> 4): 25 bits covers 134 GiB.
            // Keeps Linux extent-tree / page-cache / NVMe FTL access monotonically ascending (~1.9x faster cold NVMe!).
            const size_t nm = b->misses.size();
            thread_local std::vector<Dsv41EngramBatch::Task> tl_tmp;
            tl_tmp.resize(nm);
            uint32_t cnt0[4096] = {};
            uint32_t cnt1[8192] = {};
            for (size_t i = 0; i < nm; ++i) {
                const uint64_t pg = (b->misses[i].row_id > 0) ? (static_cast<uint64_t>(b->misses[i].row_id) >> 4) : 0ULL;
                ++cnt0[pg & 4095ULL];
                ++cnt1[(pg >> 12) & 8191ULL];
            }
            uint32_t sum0 = 0;
            for (int i = 0; i < 4096; ++i) { uint32_t c = cnt0[i]; cnt0[i] = sum0; sum0 += c; }
            uint32_t sum1 = 0;
            for (int i = 0; i < 8192; ++i) { uint32_t c = cnt1[i]; cnt1[i] = sum1; sum1 += c; }
            for (size_t i = 0; i < nm; ++i) {
                const uint64_t pg = (b->misses[i].row_id > 0) ? (static_cast<uint64_t>(b->misses[i].row_id) >> 4) : 0ULL;
                tl_tmp[cnt0[pg & 4095ULL]++] = b->misses[i];
            }
            for (size_t i = 0; i < nm; ++i) {
                const uint64_t pg = (tl_tmp[i].row_id > 0) ? (static_cast<uint64_t>(tl_tmp[i].row_id) >> 4) : 0ULL;
                b->misses[cnt1[(pg >> 12) & 8191ULL]++] = tl_tmp[i];
            }
        }
        const int n_misses = static_cast<int>(b->misses.size());
        const int n_w = std::max(1, static_cast<int>(workers_.size()));
        const bool ring_on = io_uring_active_.load(std::memory_order_relaxed);
        int csz = chunk_max_;
        int n_tokens = 1;
        if (ring_on && n_misses <= 64) {
            // Single worker issues all <=64 decode/verify misses in 1 batched io_uring_enter (zero wake storm!)
            csz = n_misses;
            n_tokens = 1;
        } else if (!ring_on && n_misses <= n_w * 4) {
            csz = std::max(1, (n_misses + n_w - 1) / n_w);
            n_tokens = std::min(n_w, (n_misses + csz - 1) / csz);
        } else {
            const int target_chunks = n_w * 4;
            csz = std::clamp((n_misses + target_chunks - 1) / target_chunks, 16, chunk_max_);
            n_tokens = std::min(n_w, (n_misses + csz - 1) / csz);
        }
        b->chunk_size = csz;
        b->next_miss.store(0, std::memory_order_relaxed);
        b->remaining.store(n_misses, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            for (int ti = 0; ti < n_tokens; ++ti) {
                queue_.push_back(b);
            }
        }
        if (n_tokens == 1) q_cv_.notify_one();
        else q_cv_.notify_all();
    }
    return b;
}

void Dsv41EngramReader::wait_batch(const std::shared_ptr<Dsv41EngramBatch>& batch) {
    if (!batch) return;
    if (batch->remaining.load(std::memory_order_acquire) > 0) {
        std::unique_lock<std::mutex> lk(batch->mu);
        batch->cv.wait(lk, [&] { return batch->remaining.load(std::memory_order_acquire) == 0; });
    }
    for (const auto& dp : batch->dups) {
        std::memcpy(batch->dst_codes + static_cast<size_t>(dp.first) * 256ULL,
                    batch->dst_codes + static_cast<size_t>(dp.second) * 256ULL, 256ULL);
        std::memcpy(batch->dst_scales + static_cast<size_t>(dp.first) * 8ULL,
                    batch->dst_scales + static_cast<size_t>(dp.second) * 8ULL, 8ULL);
    }
}

// ============================================================================
// Dsv41Weights: 4-GPU Arena Partitioning + Parallel Load + Pinned Cold Slabs
// ============================================================================

Dsv41Weights::~Dsv41Weights() {
    release();
}

void* Dsv41Weights::alloc_host_pinned_slab(size_t bytes) {
    size_t aligned_bytes = align_up(bytes, 4096);
    HostSlab slab;

    // Dynamically consume available 2MB HugePages (reserving 1 GiB for mapped AllReduce ring/staging),
    // overridable via NEFON_DSV41_HUGEPAGE_MAX_GIB (0 disables MAP_HUGETLB).
    size_t huge_used = 0;
    for (const auto& s : host_slabs_) {
        if (s.hugetlb) huge_used += s.bytes;
    }
    if (host_slabs_.empty()) {
        if (const char* env = std::getenv("NEFON_DSV41_HUGEPAGE_MAX_GIB")) {
            long long g = std::atoll(env);
            huge_cap_bytes_ = (g > 0) ? (static_cast<size_t>(g) << 30) : 0ULL;
        } else {
            std::ifstream mf("/proc/meminfo");
            std::string key;
            size_t val = 0, hp_free = 0, hp_sz_kb = 2048;
            while (mf >> key >> val) {
                if (key == "HugePages_Free:") hp_free = val;
                else if (key == "Hugepagesize:") hp_sz_kb = val;
                std::string rest;
                std::getline(mf, rest);
            }
            const size_t free_bytes = hp_free * hp_sz_kb * 1024ULL;
            constexpr size_t kReserve = 1ULL << 30;
            huge_cap_bytes_ = (free_bytes > kReserve) ? (free_bytes - kReserve) : 0ULL;
        }
    }
    const size_t huge_cap_bytes = huge_cap_bytes_;
    const size_t huge_bytes = align_up(bytes, 2ULL << 20);
    void* p = MAP_FAILED;
    if (huge_cap_bytes > 0 && huge_used + huge_bytes <= huge_cap_bytes) {
        p = mmap(nullptr, huge_bytes, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
    }
    if (p != MAP_FAILED) {
        slab.ptr = p;
        slab.bytes = huge_bytes;
        slab.hugetlb = true;
    } else {
        if (posix_memalign(&p, 2ULL << 20, aligned_bytes) != 0 &&
            posix_memalign(&p, 4096, aligned_bytes) != 0) {
            throw std::runtime_error("Dsv41Weights: posix_memalign failed for " +
                                     std::to_string(aligned_bytes) + " bytes");
        }
#ifdef MADV_HUGEPAGE
        (void)madvise(p, aligned_bytes, MADV_HUGEPAGE);
#endif
        slab.ptr = p;
        slab.bytes = aligned_bytes;
        slab.hugetlb = false;
    }

    if (opts_.pin_cold_experts) {
        // Pin in <= 2 GiB chunks for CUDA portable DMA across all 4 GPUs
        constexpr size_t kChunk = 2ULL << 30;
        for (size_t off = 0; off < aligned_bytes; off += kChunk) {
            size_t len = std::min(kChunk, aligned_bytes - off);
            cudaError_t err = cudaHostRegister(static_cast<uint8_t*>(slab.ptr) + off, len, cudaHostRegisterPortable);
            if (err != cudaSuccess) {
                if (opts_.verbose) {
                    std::fprintf(stderr, "[Dsv41Weights] cudaHostRegister warning at off=%zu len=%zu: %s\n",
                                 off, len, cudaGetErrorString(err));
                }
                break;
            }
            slab.cuda_registered = true;
        }
    }

    total_host_pinned_bytes_ += slab.bytes;
    host_slabs_.push_back(slab);
    return slab.ptr;
}

void Dsv41Weights::free_host_slabs() {
    for (auto& s : host_slabs_) {
        if (s.cuda_registered) {
            constexpr size_t kChunk = 2ULL << 30;
            for (size_t off = 0; off < s.bytes; off += kChunk) {
                cudaHostUnregister(static_cast<uint8_t*>(s.ptr) + off);
            }
        }
        if (s.hugetlb) munmap(s.ptr, s.bytes);
        else std::free(s.ptr);
    }
    host_slabs_.clear();
    total_host_pinned_bytes_ = 0;
}

void Dsv41Weights::release() {
    engram_reader_.close();
    for (int r = 0; r < kTpRanks; ++r) {
        if (r < static_cast<int>(gpus_.size()) && (swap_stream_[r] || swap_ev_[r][0] || swap_ev_[r][1])) {
            cudaSetDevice(gpus_[r]);
        }
        if (swap_ev_[r][0]) { cudaEventDestroy(swap_ev_[r][0]); swap_ev_[r][0] = nullptr; }
        if (swap_ev_[r][1]) { cudaEventDestroy(swap_ev_[r][1]); swap_ev_[r][1] = nullptr; }
        if (swap_stream_[r]) { cudaStreamDestroy(swap_stream_[r]); swap_stream_[r] = nullptr; }
    }
    for (uint8_t* p : swap_bounce_pin_) {
        if (p) cudaFreeHost(p);
    }
    swap_bounce_pin_.clear();
    arenas_.clear();
    free_host_slabs();
    tp_mode_ = false;
    has_hot_profile_ = false;
    layers_.clear();
    mtp_layers_.clear();
    for (int r = 0; r < kTpRanks; ++r) {
        tp_layers_[r].clear();
        tp_mtp_layers_[r].clear();
        tp_head_[r] = {};
        tp_final_norm_[r] = nullptr;
    }
    layer_gpu_idx_.clear();
    d_embed_bf16_ = nullptr;
    h_embed_bf16_ = nullptr;
    d_final_norm_f32_ = nullptr;
    head_ = {};
    vram_expert_count_ = 0;
    host_expert_count_ = 0;
}

size_t Dsv41Weights::promote_hot_experts(
    int max_swaps_per_layer,
    const std::function<void(int gi, int li, int e_hot, int e_cold)>& on_swap
) {
    if (max_swaps_per_layer <= 0 || vram_expert_count_ == 0 || host_expert_count_ == 0) return 0;
    if (tp_mode_) {
        const int nl = static_cast<int>(tp_layers_[0].size());
        struct SwapPair { int li; int e_hot; int e_cold; };
        std::vector<SwapPair> plan_r[kTpRanks];
        size_t total_planned = 0;
        const uint32_t margin = has_hot_profile_ ? 16u : 1u;
        for (int li = 0; li < nl; ++li) {
            auto& hits = tp_layers_[0][li].expert_hits;
            for (int r = 0; r < kTpRanks; ++r) {
                const auto& lwr = tp_layers_[r][li];
                std::vector<int> cold_cands, vram_cands;
                for (int e = 0; e < lwr.num_experts; ++e) {
                    if (lwr.expert_host_ptrs[e] != nullptr && hits[e] > 0) cold_cands.push_back(e);
                    else if (lwr.expert_vram_ptrs[e] != nullptr) vram_cands.push_back(e);
                }
                if (cold_cands.empty() || vram_cands.empty()) continue;
                std::sort(cold_cands.begin(), cold_cands.end(), [&](int a, int b) { return hits[a] > hits[b]; });
                std::sort(vram_cands.begin(), vram_cands.end(), [&](int a, int b) { return hits[a] < hits[b]; });
                const int lim = std::min(max_swaps_per_layer, static_cast<int>(std::min(cold_cands.size(), vram_cands.size())));
                for (int k = 0; k < lim; ++k) {
                    if (hits[cold_cands[k]] <= hits[vram_cands[k]] + margin) break;
                    plan_r[r].push_back({li, cold_cands[k], vram_cands[k]});
                    ++total_planned;
                }
            }
            // Gentle EMA decay when counters grow large so the cache stays adaptable across topics
            uint32_t mx_h = 0;
            for (uint32_t v : hits) if (v > mx_h) mx_h = v;
            if (mx_h > 4096u) {
                for (uint32_t& v : hits) v = (v + 1u) >> 1;
            }
        }
        if (total_planned == 0) return 0;
        if (swap_bounce_pin_.size() != kTpRanks) {
            for (uint8_t* p : swap_bounce_pin_) if (p) cudaFreeHost(p);
            swap_bounce_pin_.assign(kTpRanks, nullptr);
            for (int r = 0; r < kTpRanks; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[r]));
                HF_CUDA_CHECK(cudaHostAlloc(&swap_bounce_pin_[r], 16ULL << 20, cudaHostAllocDefault));
            }
        }
        std::vector<std::thread> ths;
        for (int r = 0; r < kTpRanks; ++r) {
            if (plan_r[r].empty()) continue;
            ths.emplace_back([&, r]() {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[r]));
                if (!swap_stream_[r]) HF_CUDA_CHECK(cudaStreamCreateWithFlags(&swap_stream_[r], cudaStreamNonBlocking));
                if (!swap_ev_[r][0])  HF_CUDA_CHECK(cudaEventCreateWithFlags(&swap_ev_[r][0], cudaEventDisableTiming));
                if (!swap_ev_[r][1])  HF_CUDA_CHECK(cudaEventCreateWithFlags(&swap_ev_[r][1], cudaEventDisableTiming));
                cudaStream_t stream = swap_stream_[r];
                cudaEvent_t ev[2] = {swap_ev_[r][0], swap_ev_[r][1]};
                uint8_t* bounce[2] = { swap_bounce_pin_[r], swap_bounce_pin_[r] + (8ULL << 20) };
                struct Pending { uint8_t* hptr = nullptr; size_t eb = 0; int li = -1; int eh = -1; int ec = -1; uint8_t* vptr = nullptr; };
                Pending pend[2];
                auto finish_slot = [&](int sl) {
                    if (!pend[sl].hptr) return;
                    HF_CUDA_CHECK(cudaEventSynchronize(ev[sl]));
                    std::memcpy(pend[sl].hptr, bounce[sl], pend[sl].eb);
                    auto& lw = tp_layers_[r][pend[sl].li];
                    lw.expert_vram_ptrs[pend[sl].eh] = pend[sl].vptr;
                    lw.expert_host_ptrs[pend[sl].eh] = nullptr;
                    lw.expert_host_ptrs[pend[sl].ec] = pend[sl].hptr;
                    lw.expert_vram_ptrs[pend[sl].ec] = nullptr;
                    if (on_swap) on_swap(r, pend[sl].li, pend[sl].eh, pend[sl].ec);
                    pend[sl].hptr = nullptr;
                };
                int sl = 0;
                for (const auto& sp : plan_r[r]) {
                    finish_slot(sl);
                    auto& lw = tp_layers_[r][sp.li];
                    const size_t eb = lw.expert_layout.total_bytes;
                    uint8_t* vptr = const_cast<uint8_t*>(lw.expert_vram_ptrs[sp.e_cold]);
                    uint8_t* hptr = const_cast<uint8_t*>(lw.expert_host_ptrs[sp.e_hot]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(bounce[sl], vptr, eb, cudaMemcpyDeviceToHost, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(vptr, hptr, eb, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaEventRecord(ev[sl], stream));
                    pend[sl] = {hptr, eb, sp.li, sp.e_hot, sp.e_cold, vptr};
                    sl ^= 1;
                }
                finish_slot(0);
                finish_slot(1);
            });
        }
        for (auto& th : ths) th.join();
        return total_planned;
    }
    const int ng = static_cast<int>(gpus_.size());
    std::atomic<size_t> total_swaps{0};
    std::vector<std::thread> ths;
    ths.reserve(ng);
    for (int gi = 0; gi < ng; ++gi) {
        ths.emplace_back([&, gi]() {
            uint8_t* bounce = (gi < static_cast<int>(swap_bounce_pin_.size())) ? swap_bounce_pin_[gi] : nullptr;
            if (!bounce) return;
            HF_CUDA_CHECK(cudaSetDevice(gpus_[gi]));
            cudaStream_t stream = nullptr;
            HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            size_t local_swaps = 0;
            for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
                auto& lw = layers_[li];
                if (lw.gpu_idx != gi || lw.expert_hits.size() != static_cast<size_t>(lw.num_experts)) continue;
                std::vector<int> cold_cands, vram_cands;
                cold_cands.reserve(lw.num_experts);
                vram_cands.reserve(lw.num_experts);
                for (int e = 0; e < lw.num_experts; ++e) {
                    if (lw.expert_host_ptrs[e] != nullptr && lw.expert_hits[e] > 0) cold_cands.push_back(e);
                    else if (lw.expert_vram_ptrs[e] != nullptr) vram_cands.push_back(e);
                }
                if (cold_cands.empty() || vram_cands.empty()) continue;
                std::sort(cold_cands.begin(), cold_cands.end(), [&](int a, int b) {
                    return lw.expert_hits[a] > lw.expert_hits[b];
                });
                std::sort(vram_cands.begin(), vram_cands.end(), [&](int a, int b) {
                    return lw.expert_hits[a] < lw.expert_hits[b];
                });
                const size_t eb = lw.expert_layout.total_bytes;
                const int lim = std::min(max_swaps_per_layer,
                                         static_cast<int>(std::min(cold_cands.size(), vram_cands.size())));
                for (int k = 0; k < lim; ++k) {
                    const int e_hot = cold_cands[k];
                    const int e_cold = vram_cands[k];
                    if (lw.expert_hits[e_hot] <= lw.expert_hits[e_cold] + 1) break;
                    uint8_t* vptr = const_cast<uint8_t*>(lw.expert_vram_ptrs[e_cold]);
                    uint8_t* hptr = const_cast<uint8_t*>(lw.expert_host_ptrs[e_hot]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(bounce, vptr, eb, cudaMemcpyDeviceToHost, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(vptr, hptr, eb, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::memcpy(hptr, bounce, eb);
                    lw.expert_vram_ptrs[e_hot] = vptr;
                    lw.expert_host_ptrs[e_hot] = nullptr;
                    lw.expert_host_ptrs[e_cold] = hptr;
                    lw.expert_vram_ptrs[e_cold] = nullptr;
                    if (on_swap) on_swap(gi, li, e_hot, e_cold);
                    ++local_swaps;
                }
            }
            HF_CUDA_CHECK(cudaStreamDestroy(stream));
            total_swaps.fetch_add(local_swaps, std::memory_order_relaxed);
        });
    }
    for (auto& th : ths) th.join();
    return total_swaps.load();
}

size_t Dsv41Weights::total_vram_used_bytes() const {
    size_t tot = 0;
    for (const auto& a : arenas_) {
        if (a) tot += a->used();
    }
    return tot;
}


void Dsv41Weights::load_tp4(const std::string& model_dir, const SafetensorsLoader& st, const Dsv41LoadOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    tp_mode_ = true;
    constexpr int ng = kTpRanks;
    const int nl = cfg_.num_hidden_layers;
    const int n_mtp = opts.load_mtp ? cfg_.num_nextn_predict_layers : 0;

    for (int r = 0; r < ng; ++r) {
        tp_layers_[r].resize(nl);
        tp_mtp_layers_[r].resize(n_mtp);
    }

    // 1. Keep embed.weight in pinned host RAM (1.32 GiB saved from GPU VRAM -> +105 VRAM experts!)
    {
        const auto& einfo = st.get_info("embed.weight");
        void* p = alloc_host_pinned_slab(einfo.nbytes);
        std::memcpy(p, st.raw_ptr("embed.weight"), einfo.nbytes);
        h_embed_bf16_ = static_cast<const __nv_bfloat16*>(p);
    }

    // 2. Discover per-rank sharded expert blob layouts
    for (int li = 0; li < nl; ++li) {
        const std::string ep0 = "layers." + std::to_string(li) + ".ffn.experts.0";
        const int bw1 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w1.trellis").shape[2]);
        const int bw3 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w3.trellis").shape[2]);
        const int bw2 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w2.trellis").shape[2]);
        for (int r = 0; r < ng; ++r) {
            auto& lw = tp_layers_[r][li];
            lw.layer_id = li;
            lw.gpu_idx = r;
            lw.device_id = gpus_[r];
            lw.num_experts = cfg_.n_routed_experts;
            lw.expert_layout = Dsv41ExpertBlobLayout::make(cfg_.hidden_size, tp_inter_size(li, r), bw1, bw3, bw2);
            lw.expert_vram_ptrs.assign(lw.num_experts, nullptr);
            lw.expert_host_ptrs.assign(lw.num_experts, nullptr);
            lw.expert_hits.assign(lw.num_experts, 0);
        }
    }
    for (int mi = 0; mi < n_mtp; ++mi) {
        const std::string ep0 = "mtp." + std::to_string(mi) + ".ffn.experts.0";
        const int bw1 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w1.trellis").shape[2]);
        const int bw3 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w3.trellis").shape[2]);
        const int bw2 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w2.trellis").shape[2]);
        for (int r = 0; r < ng; ++r) {
            auto& mw = tp_mtp_layers_[r][mi];
            mw.layer_id = nl + mi;
            mw.gpu_idx = r;
            mw.device_id = gpus_[r];
            mw.num_experts = cfg_.dspark_n_routed_experts;
            mw.expert_layout = Dsv41ExpertBlobLayout::make(cfg_.hidden_size, tp_inter_size(nl + mi, r), bw1, bw3, bw2);
            mw.expert_vram_ptrs.assign(mw.num_experts, nullptr);
            mw.expert_host_ptrs.assign(mw.num_experts, nullptr);
        }
    }

    auto load_dense_tp = [&](int r, Dsv41DenseLayerWeights& lw, const std::string& pfx, int lid, bool is_mtp,
                             void* bounce, size_t bounce_cap, cudaStream_t stream) {
        StaticGpuArena& arena = *arenas_[r];
        const int H = cfg_.hidden_size;
        const int hc = cfg_.hc_mult;
        const int q_a_dim = cfg_.q_lora_rank;
        const int kv_a_dim = cfg_.head_dim;
        const int nh = cfg_.num_attention_heads;
        const int hpg = nh / cfg_.o_groups; // 8 heads per o_group
        const int og_r = tp_og_size(r);
        const int og_off = tp_og_offset(r);
        const int nh_r = og_r * hpg;
        const int nh_off = og_off * hpg;
        const int hd = cfg_.head_dim;
        const int slice_out = cfg_.o_lora_rank;
        const int inter = cfg_.moe_intermediate_size;
        const int inter_r = tp_inter_size(lid, r);
        const int inter_off = tp_inter_offset(lid, r);

        lw.attn_norm = upload_as_f32(st, pfx + "attn_norm.weight", arena, bounce, bounce_cap, stream);
        lw.ffn_norm  = upload_as_f32(st, pfx + "ffn_norm.weight", arena, bounce, bounce_cap, stream);
        lw.hc_attn_base  = upload_as_f32(st, pfx + "hc_attn_base", arena, bounce, bounce_cap, stream);
        lw.hc_attn_fn    = upload_as_f32(st, pfx + "hc_attn_fn", arena, bounce, bounce_cap, stream);
        lw.hc_attn_scale = upload_as_f32(st, pfx + "hc_attn_scale", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_base   = upload_as_f32(st, pfx + "hc_ffn_base", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_fn     = upload_as_f32(st, pfx + "hc_ffn_fn", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_scale  = upload_as_f32(st, pfx + "hc_ffn_scale", arena, bounce, bounce_cap, stream);

        lw.attn_sink = upload_as_f32_slice(st, pfx + "attn.attn_sink", arena, bounce, bounce_cap, stream,
                                           static_cast<size_t>(nh_off), nh_r);
        lw.q_norm    = upload_as_f32(st, pfx + "attn.q_norm.weight", arena, bounce, bounce_cap, stream);
        lw.kv_norm   = upload_as_f32(st, pfx + "attn.kv_norm.weight", arena, bounce, bounce_cap, stream);

        lw.wq_a = upload_exl3_linear(st, pfx + "attn.wq_a", arena, bounce, bounce_cap, stream, H, q_a_dim);
        lw.wq_b = upload_exl3_linear_slice(st, pfx + "attn.wq_b", arena, bounce, bounce_cap, stream,
                                           q_a_dim, nh * hd, 0, q_a_dim, nh_off * hd, nh_r * hd);
        lw.wkv  = upload_exl3_linear(st, pfx + "attn.wkv", arena, bounce, bounce_cap, stream, H, kv_a_dim);
        for (int g = 0; g < og_r; ++g) {
            lw.wo_a[g] = upload_exl3_linear(st, pfx + "attn.wo_a.slice." + std::to_string(og_off + g),
                                            arena, bounce, bounce_cap, stream, hpg * hd, slice_out);
        }
        lw.wo_b = upload_exl3_linear_slice(st, pfx + "attn.wo_b", arena, bounce, bounce_cap, stream,
                                           cfg_.o_groups * slice_out, H, og_off * slice_out, og_r * slice_out, 0, H);

        if (!is_mtp && cfg_.is_kv_source(lid)) {
            lw.compressor.present = true;
            lw.compressor.ratio = cfg_.ratio_for_layer(lid);
            const std::string cpfx = pfx + "attn.compressor.";
            lw.compressor.ape  = upload_as_f32(st, cpfx + "ape", arena, bounce, bounce_cap, stream);
            lw.compressor.norm = upload_as_f32(st, cpfx + "norm.weight", arena, bounce, bounce_cap, stream);
            lw.compressor.wkv  = static_cast<const half*>(upload_raw_tensor(st, cpfx + "wkv.weight", arena, bounce, bounce_cap, stream));
            if (st.has_tensor(cpfx + "wgate.weight")) {
                lw.compressor.wgate = static_cast<const half*>(upload_raw_tensor(st, cpfx + "wgate.weight", arena, bounce, bounce_cap, stream));
            }
        }
        if (!is_mtp && cfg_.is_index_source(lid)) {
            lw.indexer.present = true;
            lw.indexer.owns_kv = cfg_.is_kv_source(lid);
            const std::string ipfx = pfx + "attn.indexer.";
            lw.indexer.wq_b = upload_exl3_linear(st, ipfx + "wq_b", arena, bounce, bounce_cap, stream,
                                                 q_a_dim, cfg_.index_n_heads * cfg_.index_head_dim);
            lw.indexer.weights_proj = static_cast<const half*>(upload_raw_tensor(st, ipfx + "weights_proj.weight", arena, bounce, bounce_cap, stream));
            if (lw.indexer.owns_kv) {
                lw.indexer.k_norm = upload_as_f32(st, ipfx + "k_norm.weight", arena, bounce, bounce_cap, stream);
                lw.indexer.wk = static_cast<const half*>(upload_raw_tensor(st, ipfx + "wk.weight", arena, bounce, bounce_cap, stream));
            }
        }
        if (!is_mtp) {
            for (int ei = 0; ei < static_cast<int>(cfg_.engram_layer_ids.size()); ++ei) {
                if (cfg_.engram_layer_ids[ei] == lid && r == tp_engram_owner(ei)) {
                    lw.engram.present = true;
                    lw.engram.engram_idx = ei;
                    const std::string epfx = pfx + "engram.";
                    const size_t n_qk = static_cast<size_t>(hc) * H;
                    const uint16_t* q_u = static_cast<const uint16_t*>(st.raw_ptr(epfx + "q_weight"));
                    const uint16_t* k_u = static_cast<const uint16_t*>(st.raw_ptr(epfx + "k_weight"));
                    std::vector<float> qk(n_qk);
                    for (size_t i = 0; i < n_qk; ++i) qk[i] = bf16_bits_to_f32(q_u[i]) * bf16_bits_to_f32(k_u[i]);
                    float* d_qk = arena.alloc_typed<float>(n_qk, "engram_qk_prod", 256);
                    copy_raw_h2d(qk.data(), d_qk, n_qk * sizeof(float), bounce, bounce_cap, stream);
                    lw.engram.qk_prod = d_qk;
                    lw.engram.wkv = static_cast<const half*>(upload_raw_tensor(st, epfx + "wkv.weight", arena, bounce, bounce_cap, stream));
                }
            }
        }

        lw.gate_weight = static_cast<const half*>(upload_raw_tensor(st, pfx + "ffn.gate.weight", arena, bounce, bounce_cap, stream));
        lw.gate_bias   = upload_as_f32(st, pfx + "ffn.gate.bias", arena, bounce, bounce_cap, stream);
        if (!is_mtp && st.has_tensor(pfx + "ffn.gate.bias_vl")) {
            lw.gate_bias_vl = upload_as_f32(st, pfx + "ffn.gate.bias_vl", arena, bounce, bounce_cap, stream);
        }
        lw.shared_w1   = upload_exl3_linear_slice(st, pfx + "ffn.shared_experts.w1", arena, bounce, bounce_cap, stream,
                                                  H, inter, 0, H, inter_off, inter_r);
        lw.shared_w3   = upload_exl3_linear_slice(st, pfx + "ffn.shared_experts.w3", arena, bounce, bounce_cap, stream,
                                                  H, inter, 0, H, inter_off, inter_r);
        lw.shared_w2   = upload_exl3_linear_slice(st, pfx + "ffn.shared_experts.w2", arena, bounce, bounce_cap, stream,
                                                  inter, H, inter_off, inter_r, 0, H);

        if (is_mtp && st.has_tensor(pfx + "main_norm.weight")) {
            lw.main_norm = upload_as_f32(st, pfx + "main_norm.weight", arena, bounce, bounce_cap, stream);
            lw.main_proj = upload_exl3_linear(st, pfx + "main_proj", arena, bounce, bounce_cap, stream,
                                              (cfg_.hc_mult - 1) * H, H);
        }
        if (is_mtp && st.has_tensor(pfx + "norm.weight")) {
            lw.mtp_norm = upload_as_f32(st, pfx + "norm.weight", arena, bounce, bounce_cap, stream);
            if (st.has_tensor(pfx + "confidence_head.proj.weight")) {
                lw.confidence_proj = static_cast<const half*>(upload_raw_tensor(st, pfx + "confidence_head.proj.weight", arena, bounce, bounce_cap, stream));
            }
            if (st.has_tensor(pfx + "markov_head.markov_w1.weight")) {
                lw.markov_w1 = static_cast<const __nv_bfloat16*>(upload_raw_tensor(st, pfx + "markov_head.markov_w1.weight", arena, bounce, bounce_cap, stream));
                const int mr = cfg_.dspark_markov_rank;
                const size_t vo = static_cast<size_t>(tp_vocab_offset(r)) * mr * sizeof(uint16_t);
                const size_t vb = static_cast<size_t>(tp_vocab_size(r)) * mr * sizeof(uint16_t);
                lw.markov_w2 = static_cast<const half*>(upload_raw_slice(st, pfx + "markov_head.markov_w2.weight", arena, bounce, bounce_cap, stream, vo, vb));
            }
        }
    };

    // 3. Parallel upload of dense trunk + sharded lm_head + MTP across all 4 GPUs
    {
        std::vector<std::thread> ths;
        for (int r = 0; r < ng; ++r) {
            ths.emplace_back([&, r]() {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[r]));
                cudaStream_t stream = nullptr;
                HF_CUDA_CHECK(cudaStreamCreate(&stream));
                constexpr size_t kBounce = 32ULL << 20;
                void* bounce = nullptr;
                HF_CUDA_CHECK(cudaHostAlloc(&bounce, kBounce, cudaHostAllocDefault));
                for (int li = 0; li < nl; ++li) {
                    load_dense_tp(r, tp_layers_[r][li], "layers." + std::to_string(li) + ".", li, false, bounce, kBounce, stream);
                }
                tp_final_norm_[r] = upload_as_f32(st, "norm.weight", *arenas_[r], bounce, kBounce, stream);
                tp_head_[r] = upload_exl3_linear_slice(st, "head", *arenas_[r], bounce, kBounce, stream,
                                                       cfg_.hidden_size, cfg_.vocab_size,
                                                       0, cfg_.hidden_size, tp_vocab_offset(r), tp_vocab_size(r));
                for (int mi = 0; mi < n_mtp; ++mi) {
                    load_dense_tp(r, tp_mtp_layers_[r][mi], "mtp." + std::to_string(mi) + ".", nl + mi, true, bounce, kBounce, stream);
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                HF_CUDA_CHECK(cudaFreeHost(bounce));
                HF_CUDA_CHECK(cudaStreamDestroy(stream));
            });
        }
        for (auto& th : ths) th.join();
    }

    // 4. Routed experts: 100% MTP in VRAM, then uniform (or Zipf-weighted) across all 40 layers
    if (opts.load_routed_experts) {
        size_t avail[ng];
        for (int r = 0; r < ng; ++r) {
            size_t a = arenas_[r]->remaining();
            a = static_cast<size_t>(static_cast<double>(a) * std::clamp(opts.vram_experts_frac, 0.0, 1.0));
            for (int mi = 0; mi < n_mtp; ++mi) {
                const size_t mb = static_cast<size_t>(tp_mtp_layers_[r][mi].num_experts) * tp_mtp_layers_[r][mi].expert_layout.total_bytes;
                a = (a > mb) ? (a - mb) : 0;
            }
            avail[r] = a;
        }
        std::vector<double> lw_wt(nl, 1.0);
        if (static_cast<int>(opts.layer_vram_weights.size()) == nl) {
            for (int li = 0; li < nl; ++li) lw_wt[li] = std::max(0.1, static_cast<double>(opts.layer_vram_weights[li]));
        }
        double lo = 0.0, hi = static_cast<double>(cfg_.n_routed_experts) * 10.0;
        for (int it = 0; it < 40; ++it) {
            double mid = 0.5 * (lo + hi);
            bool fits = true;
            for (int r = 0; r < ng && fits; ++r) {
                size_t used = 0;
                for (int li = 0; li < nl; ++li) {
                    int cnt = std::clamp(static_cast<int>(std::floor(mid * lw_wt[li])), 0, tp_layers_[r][li].num_experts);
                    used += static_cast<size_t>(cnt) * tp_layers_[r][li].expert_layout.total_bytes;
                }
                if (used > avail[r]) fits = false;
            }
            if (fits) lo = mid; else hi = mid;
        }
        std::vector<int> vcnt(nl, 0);
        for (int li = 0; li < nl; ++li) {
            vcnt[li] = std::clamp(static_cast<int>(std::floor(lo * lw_wt[li])), 0, cfg_.n_routed_experts);
        }
        // Per-rank independent static expert pinning (100% lossless!):
        // Under asymmetric NEFON_DSV41_TP4_SHARDS (e.g. 6,5,4,3;5,6,4,3), ranks with smaller tile shards
        // (e.g. PCIe Gen3 x8 GPU 3) automatically pin 1.5x-2.2x MORE static hot experts in their 24 GiB VRAM!
        std::vector<uint8_t> in_vram_r[kTpRanks];
        for (int r = 0; r < ng; ++r) in_vram_r[r].assign(static_cast<size_t>(nl) * cfg_.n_routed_experts, 0);
        bool used_hot_profile = false;
        std::string hp_path;
        if (const char* env_hp = std::getenv("NEFON_DSV41_HOT_PROFILE"); env_hp && env_hp[0] != '\0') {
            hp_path = env_hp;
        } else {
            std::string def_hp = model_dir + "/hot_experts_tp4.txt";
            std::ifstream chk(def_hp);
            if (chk.good()) hp_path = def_hp;
        }
        if (!hp_path.empty()) {
            std::ifstream hf_in(hp_path);
            if (hf_in.good()) {
                std::vector<uint64_t> hcnt(static_cast<size_t>(nl) * cfg_.n_routed_experts, 0);
                bool ok_read = true;
                for (int li = 0; li < nl && ok_read; ++li) {
                    for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                        if (!(hf_in >> hcnt[static_cast<size_t>(li) * cfg_.n_routed_experts + e])) { ok_read = false; break; }
                    }
                }
                if (ok_read) {
                    struct Item { double gain; int li; int e; bool operator<(const Item& o) const { return gain < o.gain; } };
                    size_t picked_r[kTpRanks] = {};
                    for (int r = 0; r < ng; ++r) {
                        std::priority_queue<Item> pq;
                        for (int li = 0; li < nl; ++li) {
                            const size_t eb = std::max<size_t>(1, tp_layers_[r][li].expert_layout.total_bytes);
                            const double inv_b = 1.0 / static_cast<double>(eb);
                            for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                                const double g = static_cast<double>(hcnt[static_cast<size_t>(li) * cfg_.n_routed_experts + e] + 1ULL) * inv_b;
                                pq.push({g, li, e});
                            }
                        }
                        size_t rem_r = avail[r];
                        while (!pq.empty()) {
                            Item it = pq.top(); pq.pop();
                            const size_t eb = tp_layers_[r][it.li].expert_layout.total_bytes;
                            if (rem_r >= eb) {
                                rem_r -= eb;
                                in_vram_r[r][static_cast<size_t>(it.li) * cfg_.n_routed_experts + it.e] = 1;
                                ++picked_r[r];
                            }
                        }
                    }
                    used_hot_profile = (picked_r[0] > 0);
                    if (used_hot_profile) {
                        has_hot_profile_ = true;
                        uint32_t prior_max = 512;
                        if (const char* pm = std::getenv("NEFON_DSV41_HOT_PRIOR_MAX"); pm && pm[0] >= '0' && pm[0] <= '9') {
                            prior_max = static_cast<uint32_t>(std::strtoul(pm, nullptr, 10));
                        }
                        if (prior_max > 0) {
                            for (int li = 0; li < nl; ++li) {
                                uint64_t mx = 0;
                                for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                                    mx = std::max(mx, hcnt[static_cast<size_t>(li) * cfg_.n_routed_experts + e]);
                                }
                                if (mx > 0 && tp_layers_[0][li].expert_hits.size() == static_cast<size_t>(cfg_.n_routed_experts)) {
                                    for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                                        uint64_t v = hcnt[static_cast<size_t>(li) * cfg_.n_routed_experts + e];
                                        tp_layers_[0][li].expert_hits[e] = static_cast<uint32_t>((v * prior_max + mx / 2) / mx);
                                    }
                                }
                            }
                        }
                        if (opts.verbose) {
                            std::printf("[Dsv41Weights TP=4] Loaded per-rank greedy Zipf hot-expert profile from %s (pinned r=[%zu,%zu,%zu,%zu], prior_max=%u)\n",
                                        hp_path.c_str(), picked_r[0], picked_r[1], picked_r[2], picked_r[3], prior_max);
                        }
                    }
                }
            }
        }
        if (!used_hot_profile) {
            for (int r = 0; r < ng; ++r) {
                double lo_r = 0.0, hi_r = static_cast<double>(cfg_.n_routed_experts) * 10.0;
                for (int it = 0; it < 40; ++it) {
                    double mid = 0.5 * (lo_r + hi_r);
                    size_t used = 0;
                    for (int li = 0; li < nl; ++li) {
                        int cnt = std::clamp(static_cast<int>(std::floor(mid * lw_wt[li])), 0, tp_layers_[r][li].num_experts);
                        used += static_cast<size_t>(cnt) * tp_layers_[r][li].expert_layout.total_bytes;
                    }
                    if (used <= avail[r]) lo_r = mid; else hi_r = mid;
                }
                for (int li = 0; li < nl; ++li) {
                    int cnt = std::clamp(static_cast<int>(std::floor(lo_r * lw_wt[li])), 0, cfg_.n_routed_experts);
                    for (int e = 0; e < cnt; ++e) in_vram_r[r][static_cast<size_t>(li) * cfg_.n_routed_experts + e] = 1;
                }
            }
        }

        struct VramJob { int id; int e; uint8_t* dst; };
        struct HostJob { int li; int r; int e; size_t sidx; size_t soff; };
        std::vector<VramJob> vjobs[ng];
        std::vector<HostJob> hjobs;

        for (int mi = 0; mi < n_mtp; ++mi) {
            for (int e = 0; e < tp_mtp_layers_[0][mi].num_experts; ++e) {
                for (int r = 0; r < ng; ++r) {
                    const size_t eb = tp_mtp_layers_[r][mi].expert_layout.total_bytes;
                    uint8_t* dp = static_cast<uint8_t*>(arenas_[r]->alloc(eb, "tp_mtp_exp", 256));
                    tp_mtp_layers_[r][mi].expert_vram_ptrs[e] = dp;
                    vjobs[r].push_back({-1 - mi, e, dp});
                }
                ++vram_expert_count_;
            }
        }

        constexpr size_t kMaxSlabBytes = 2ULL << 30;
        std::vector<size_t> slab_sizes;
        size_t cur_sb = 0;
        size_t rank_vram_cnt[kTpRanks] = {};
        size_t rank_host_cnt[kTpRanks] = {};
        for (int li = 0; li < nl; ++li) {
            for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                for (int r = 0; r < ng; ++r) {
                    const size_t eb = tp_layers_[r][li].expert_layout.total_bytes;
                    const bool want_vram = (in_vram_r[r][static_cast<size_t>(li) * cfg_.n_routed_experts + e] != 0) &&
                                           (arenas_[r]->remaining() >= eb);
                    if (want_vram) {
                        uint8_t* dp = static_cast<uint8_t*>(arenas_[r]->alloc(eb, "tp_vram_exp", 256));
                        tp_layers_[r][li].expert_vram_ptrs[e] = dp;
                        vjobs[r].push_back({li, e, dp});
                        ++rank_vram_cnt[r];
                    } else {
                        if (cur_sb + eb > kMaxSlabBytes && cur_sb > 0) {
                            slab_sizes.push_back(cur_sb);
                            cur_sb = 0;
                        }
                        hjobs.push_back({li, r, e, slab_sizes.size(), cur_sb});
                        cur_sb += eb;
                        ++rank_host_cnt[r];
                    }
                }
            }
        }
        size_t sum_vram = 0, max_host = 0;
        for (int r = 0; r < ng; ++r) {
            sum_vram += rank_vram_cnt[r];
            max_host = std::max(max_host, rank_host_cnt[r]);
        }
        vram_expert_count_ += (sum_vram + static_cast<size_t>(ng / 2)) / static_cast<size_t>(ng);
        host_expert_count_ += max_host;
        if (cur_sb > 0) slab_sizes.push_back(cur_sb);
        std::vector<uint8_t*> slab_bases;
        for (size_t sb : slab_sizes) slab_bases.push_back(static_cast<uint8_t*>(alloc_host_pinned_slab(sb)));
        for (const auto& hj : hjobs) {
            tp_layers_[hj.r][hj.li].expert_host_ptrs[hj.e] = slab_bases[hj.sidx] + hj.soff;
        }

        std::vector<std::thread> ths;
        for (int r = 0; r < ng; ++r) {
            ths.emplace_back([&, r]() {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[r]));
                cudaStream_t stream = nullptr;
                HF_CUDA_CHECK(cudaStreamCreate(&stream));
                constexpr size_t kMaxEb = 8ULL << 20;
                uint8_t* bounce[2] = {};
                cudaEvent_t ev[2] = {};
                for (int b = 0; b < 2; ++b) {
                    HF_CUDA_CHECK(cudaHostAlloc(&bounce[b], kMaxEb, cudaHostAllocDefault));
                    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
                }
                int slot = 0;
                for (const auto& vj : vjobs[r]) {
                    HF_CUDA_CHECK(cudaEventSynchronize(ev[slot]));
                    const int lid = (vj.id >= 0) ? vj.id : (nl + (-1 - vj.id));
                    const auto& lay = (vj.id >= 0) ? tp_layers_[r][vj.id].expert_layout : tp_mtp_layers_[r][-1 - vj.id].expert_layout;
                    const std::string pfx = (vj.id >= 0)
                        ? ("layers." + std::to_string(vj.id) + ".ffn.experts." + std::to_string(vj.e))
                        : ("mtp." + std::to_string(-1 - vj.id) + ".ffn.experts." + std::to_string(vj.e));
                    copy_expert_blob_slice(st, pfx, cfg_.hidden_size, cfg_.moe_intermediate_size,
                                           tp_inter_offset(lid, r), tp_inter_size(lid, r), lay, bounce[slot]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(vj.dst, bounce[slot], lay.total_bytes, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaEventRecord(ev[slot], stream));
                    slot ^= 1;
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int b = 0; b < 2; ++b) { cudaEventDestroy(ev[b]); cudaFreeHost(bounce[b]); }
                HF_CUDA_CHECK(cudaStreamDestroy(stream));
            });
        }
        std::atomic<size_t> next_hj{0};
        for (int ti = 0; ti < 20; ++ti) {
            ths.emplace_back([&]() {
                while (true) {
                    size_t idx = next_hj.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= hjobs.size()) break;
                    const auto& hj = hjobs[idx];
                    auto& lw = tp_layers_[hj.r][hj.li];
                    uint8_t* dst = const_cast<uint8_t*>(lw.expert_host_ptrs[hj.e]);
                    copy_expert_blob_slice(st, "layers." + std::to_string(hj.li) + ".ffn.experts." + std::to_string(hj.e),
                                           cfg_.hidden_size, cfg_.moe_intermediate_size,
                                           tp_inter_offset(hj.li, hj.r), tp_inter_size(hj.li, hj.r),
                                           lw.expert_layout, dst);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    for (auto& a : arenas_) a->freeze();
    if (opts.load_engram) engram_reader_.open(model_dir, cfg_, opts.engram_io_threads, opts.engram_cache_rows);

    if (opts.verbose) {
        size_t hp_used_b = 0;
        for (const auto& s : host_slabs_) if (s.hugetlb) hp_used_b += s.bytes;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[Dsv41Weights TP=4] Loaded across 4 GPUs in %.2f s: VRAM=%.2f GiB, HostPinned=%.2f GiB (HugeTLB=%.2f GiB), "
                    "experts(vram=%zu, host=%zu), mtp=%d\n",
                    dt, total_vram_used_bytes() / (1024.0 * 1024.0 * 1024.0),
                    total_host_pinned_bytes_ / (1024.0 * 1024.0 * 1024.0), hp_used_b / (1024.0 * 1024.0 * 1024.0),
                    vram_expert_count_, host_expert_count_, n_mtp);
    }
}

void Dsv41Weights::load(const std::string& model_dir, const Dsv41LoadOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    release();
    opts_ = opts;
    cfg_ = Dsv41Config::load_from_model_dir(model_dir);

    int dev_count = 0;
    HF_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) throw std::runtime_error("Dsv41Weights: no CUDA GPUs found");

    gpus_.clear();
    if (opts.gpus.empty()) {
        gpus_.push_back(0);
    } else {
        for (int g : opts.gpus) {
            if (g >= 0 && g < dev_count) gpus_.push_back(g);
        }
        if (gpus_.empty()) gpus_.push_back(0);
    }
    const int ng = static_cast<int>(gpus_.size());

    // Partition 40 layers across GPUs cleanly:
    // On 4 GPUs: [0..7], [8..15], [16..29] (includes all 8 2bpw layers), [30..39 + head + mtp]
    if (opts.max_layers > 0 && opts.max_layers < cfg_.num_hidden_layers) cfg_.num_hidden_layers = opts.max_layers;
    layer_gpu_idx_.resize(cfg_.num_hidden_layers);
    if (ng == 4 && cfg_.num_hidden_layers == 40) {
        for (int l = 0; l < 40; ++l) {
            if (l <= 7) layer_gpu_idx_[l] = 0;
            else if (l <= 15) layer_gpu_idx_[l] = 1;
            else if (l <= 29) layer_gpu_idx_[l] = 2;
            else layer_gpu_idx_[l] = 3;
        }
    } else {
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            layer_gpu_idx_[l] = (l * ng) / cfg_.num_hidden_layers;
        }
    }

    // Index model shards only (exclude 190 GiB engram symlink shards handled by Dsv41EngramReader)
    SafetensorsLoader st;
    {
        std::vector<std::string> model_shards;
        for (const auto& entry : fs::directory_iterator(model_dir)) {
            if (entry.is_symlink()) continue;
            if (!entry.is_regular_file()) continue;
            const std::string fn = entry.path().filename().string();
            if (fn.ends_with(".safetensors")) model_shards.push_back(entry.path().string());
        }
        std::sort(model_shards.begin(), model_shards.end());
        st.open_files(model_shards);
    }

    // Initialize StaticGpuArena on each GPU reserving KV + workspace headroom
    arenas_.resize(ng);
    for (int gi = 0; gi < ng; ++gi) {
        const int dev = gpus_[gi];
        HF_CUDA_CHECK(cudaSetDevice(dev));
        size_t free_b = 0, tot_b = 0;
        HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        const size_t target = (free_b > opts.vram_reserve_bytes) ? (free_b - opts.vram_reserve_bytes) : (512ULL << 20);
        arenas_[gi] = std::make_unique<StaticGpuArena>();
        arenas_[gi]->init(dev, target, 128ULL << 20);
    }

    if (opts.enable_tp && ng == kTpRanks) {
        load_tp4(model_dir, st, opts);
        return;
    }
        layers_.resize(cfg_.num_hidden_layers);
    const int n_mtp = opts.load_mtp ? cfg_.num_nextn_predict_layers : 0;
    mtp_layers_.resize(n_mtp);

    // Discover per-layer expert blob layouts from header shapes
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        auto& lw = layers_[li];
        lw.layer_id = li;
        lw.gpu_idx = layer_gpu_idx_[li];
        lw.device_id = gpus_[lw.gpu_idx];
        lw.num_experts = cfg_.n_routed_experts;
        const std::string ep0 = "layers." + std::to_string(li) + ".ffn.experts.0";
        const int bw1 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w1.trellis").shape[2]);
        const int bw3 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w3.trellis").shape[2]);
        const int bw2 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w2.trellis").shape[2]);
        lw.expert_layout = Dsv41ExpertBlobLayout::make(cfg_.hidden_size, cfg_.moe_intermediate_size, bw1, bw3, bw2);
        lw.expert_vram_ptrs.assign(lw.num_experts, nullptr);
        lw.expert_host_ptrs.assign(lw.num_experts, nullptr);
        lw.expert_hits.assign(lw.num_experts, 0);
    }
    for (int mi = 0; mi < n_mtp; ++mi) {
        auto& mw = mtp_layers_[mi];
        mw.layer_id = cfg_.num_hidden_layers + mi;
        mw.gpu_idx = ng - 1;
        mw.device_id = gpus_[mw.gpu_idx];
        mw.num_experts = cfg_.dspark_n_routed_experts;
        const std::string ep0 = "mtp." + std::to_string(mi) + ".ffn.experts.0";
        const int bw1 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w1.trellis").shape[2]);
        const int bw3 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w3.trellis").shape[2]);
        const int bw2 = dsv41_bits_from_last_dim(st.get_info(ep0 + ".w2.trellis").shape[2]);
        mw.expert_layout = Dsv41ExpertBlobLayout::make(cfg_.hidden_size, cfg_.moe_intermediate_size, bw1, bw3, bw2);
        mw.expert_vram_ptrs.assign(mw.num_experts, nullptr);
        mw.expert_host_ptrs.assign(mw.num_experts, nullptr);
    }

    auto load_dense_block = [&](Dsv41DenseLayerWeights& lw, const std::string& pfx, bool is_mtp,
                                void* bounce, size_t bounce_cap, cudaStream_t stream) {
        StaticGpuArena& arena = *arenas_[lw.gpu_idx];
        const int H = cfg_.hidden_size;
        const int hc = cfg_.hc_mult;
        const int q_a_dim = cfg_.q_lora_rank;
        const int kv_a_dim = cfg_.head_dim;
        const int nh = cfg_.num_attention_heads;
        const int hd = cfg_.head_dim; // 512
        const int wo_slices = cfg_.o_groups; // 8
        const int slice_out = cfg_.o_lora_rank;   // 1024
        const int inter = cfg_.moe_intermediate_size; // 2304

        lw.attn_norm = upload_as_f32(st, pfx + "attn_norm.weight", arena, bounce, bounce_cap, stream);
        lw.ffn_norm  = upload_as_f32(st, pfx + "ffn_norm.weight", arena, bounce, bounce_cap, stream);
        lw.hc_attn_base  = upload_as_f32(st, pfx + "hc_attn_base", arena, bounce, bounce_cap, stream);
        lw.hc_attn_fn    = upload_as_f32(st, pfx + "hc_attn_fn", arena, bounce, bounce_cap, stream);
        lw.hc_attn_scale = upload_as_f32(st, pfx + "hc_attn_scale", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_base   = upload_as_f32(st, pfx + "hc_ffn_base", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_fn     = upload_as_f32(st, pfx + "hc_ffn_fn", arena, bounce, bounce_cap, stream);
        lw.hc_ffn_scale  = upload_as_f32(st, pfx + "hc_ffn_scale", arena, bounce, bounce_cap, stream);

        lw.attn_sink = upload_as_f32(st, pfx + "attn.attn_sink", arena, bounce, bounce_cap, stream);
        lw.q_norm    = upload_as_f32(st, pfx + "attn.q_norm.weight", arena, bounce, bounce_cap, stream);
        lw.kv_norm   = upload_as_f32(st, pfx + "attn.kv_norm.weight", arena, bounce, bounce_cap, stream);

        lw.wq_a = upload_exl3_linear(st, pfx + "attn.wq_a", arena, bounce, bounce_cap, stream, H, q_a_dim);
        lw.wq_b = upload_exl3_linear(st, pfx + "attn.wq_b", arena, bounce, bounce_cap, stream, q_a_dim, nh * hd);
        lw.wkv  = upload_exl3_linear(st, pfx + "attn.wkv",  arena, bounce, bounce_cap, stream, H, kv_a_dim);
        for (int s = 0; s < wo_slices; ++s) {
            lw.wo_a[s] = upload_exl3_linear(st, pfx + "attn.wo_a.slice." + std::to_string(s),
                                            arena, bounce, bounce_cap, stream, (nh / wo_slices) * hd, slice_out);
        }
        lw.wo_b = upload_exl3_linear(st, pfx + "attn.wo_b", arena, bounce, bounce_cap, stream,
                                     wo_slices * slice_out, H);

        if (!is_mtp && cfg_.is_kv_source(lw.layer_id)) {
            lw.compressor.present = true;
            lw.compressor.ratio = cfg_.ratio_for_layer(lw.layer_id);
            const std::string cpfx = pfx + "attn.compressor.";
            lw.compressor.ape  = upload_as_f32(st, cpfx + "ape", arena, bounce, bounce_cap, stream);
            lw.compressor.norm = upload_as_f32(st, cpfx + "norm.weight", arena, bounce, bounce_cap, stream);
            lw.compressor.wkv  = static_cast<const half*>(
                upload_raw_tensor(st, cpfx + "wkv.weight", arena, bounce, bounce_cap, stream));
            if (st.has_tensor(cpfx + "wgate.weight")) {
                lw.compressor.wgate = static_cast<const half*>(
                    upload_raw_tensor(st, cpfx + "wgate.weight", arena, bounce, bounce_cap, stream));
            }
        }
        if (!is_mtp && cfg_.is_index_source(lw.layer_id)) {
            lw.indexer.present = true;
            lw.indexer.owns_kv = cfg_.is_kv_source(lw.layer_id);
            const std::string ipfx = pfx + "attn.indexer.";
            lw.indexer.wq_b = upload_exl3_linear(st, ipfx + "wq_b", arena, bounce, bounce_cap, stream,
                                                 q_a_dim, cfg_.index_n_heads * cfg_.index_head_dim);
            lw.indexer.weights_proj = static_cast<const half*>(
                upload_raw_tensor(st, ipfx + "weights_proj.weight", arena, bounce, bounce_cap, stream));
            if (lw.indexer.owns_kv) {
                lw.indexer.k_norm = upload_as_f32(st, ipfx + "k_norm.weight", arena, bounce, bounce_cap, stream);
                lw.indexer.wk = static_cast<const half*>(
                    upload_raw_tensor(st, ipfx + "wk.weight", arena, bounce, bounce_cap, stream));
            }
        }
        if (!is_mtp) {
            for (int ei = 0; ei < static_cast<int>(cfg_.engram_layer_ids.size()); ++ei) {
                if (cfg_.engram_layer_ids[ei] == lw.layer_id) {
                    lw.engram.present = true;
                    lw.engram.engram_idx = ei;
                    const std::string epfx = pfx + "engram.";
                    const size_t n_qk = static_cast<size_t>(hc) * H;
                    const uint16_t* q_u = static_cast<const uint16_t*>(st.raw_ptr(epfx + "q_weight"));
                    const uint16_t* k_u = static_cast<const uint16_t*>(st.raw_ptr(epfx + "k_weight"));
                    std::vector<float> qk(n_qk);
                    for (size_t i = 0; i < n_qk; ++i) {
                        qk[i] = bf16_bits_to_f32(q_u[i]) * bf16_bits_to_f32(k_u[i]);
                    }
                    float* d_qk = arena.alloc_typed<float>(n_qk, "engram_qk_prod", 256);
                    copy_raw_h2d(qk.data(), d_qk, n_qk * sizeof(float), bounce, bounce_cap, stream);
                    lw.engram.qk_prod = d_qk;
                    lw.engram.wkv = static_cast<const half*>(
                        upload_raw_tensor(st, epfx + "wkv.weight", arena, bounce, bounce_cap, stream));
                }
            }
        }

        lw.gate_weight = static_cast<const half*>(
            upload_raw_tensor(st, pfx + "ffn.gate.weight", arena, bounce, bounce_cap, stream));
        lw.gate_bias = upload_as_f32(st, pfx + "ffn.gate.bias", arena, bounce, bounce_cap, stream);
        if (!is_mtp && st.has_tensor(pfx + "ffn.gate.bias_vl")) {
            lw.gate_bias_vl = upload_as_f32(st, pfx + "ffn.gate.bias_vl", arena, bounce, bounce_cap, stream);
        }
        lw.shared_w1 = upload_exl3_linear(st, pfx + "ffn.shared_experts.w1", arena, bounce, bounce_cap, stream, H, inter);
        lw.shared_w3 = upload_exl3_linear(st, pfx + "ffn.shared_experts.w3", arena, bounce, bounce_cap, stream, H, inter);
        lw.shared_w2 = upload_exl3_linear(st, pfx + "ffn.shared_experts.w2", arena, bounce, bounce_cap, stream, inter, H);

        if (is_mtp && st.has_tensor(pfx + "main_norm.weight")) {
            lw.main_norm = upload_as_f32(st, pfx + "main_norm.weight", arena, bounce, bounce_cap, stream);
            lw.main_proj = upload_exl3_linear(st, pfx + "main_proj", arena, bounce, bounce_cap, stream,
                                              (cfg_.hc_mult - 1) * H, H);
        }
        if (is_mtp && st.has_tensor(pfx + "norm.weight")) {
            lw.mtp_norm = upload_as_f32(st, pfx + "norm.weight", arena, bounce, bounce_cap, stream);
            if (st.has_tensor(pfx + "confidence_head.proj.weight")) {
                lw.confidence_proj = static_cast<const half*>(
                    upload_raw_tensor(st, pfx + "confidence_head.proj.weight", arena, bounce, bounce_cap, stream));
            }
            if (st.has_tensor(pfx + "markov_head.markov_w1.weight")) {
                lw.markov_w1 = static_cast<const __nv_bfloat16*>(
                    upload_raw_tensor(st, pfx + "markov_head.markov_w1.weight", arena, bounce, bounce_cap, stream));
                lw.markov_w2 = static_cast<const half*>(
                    upload_raw_tensor(st, pfx + "markov_head.markov_w2.weight", arena, bounce, bounce_cap, stream));
            }
        }
        (void)hc;
    };

    // Phase 1: Parallel upload of ALL dense layers + embed + head across all GPUs
    {
        std::vector<std::thread> gpu_threads;
        for (int gi = 0; gi < ng; ++gi) {
            gpu_threads.emplace_back([&, gi]() {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[gi]));
                cudaStream_t stream = nullptr;
                HF_CUDA_CHECK(cudaStreamCreate(&stream));
                constexpr size_t kBounce = 32ULL << 20;
                void* bounce = nullptr;
                HF_CUDA_CHECK(cudaHostAlloc(&bounce, kBounce, cudaHostAllocDefault));

                if (gi == 0) {
                    d_embed_bf16_ = static_cast<const __nv_bfloat16*>(
                        upload_raw_tensor(st, "embed.weight", *arenas_[0], bounce, kBounce, stream));
                }
                for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
                    if (layer_gpu_idx_[li] == gi) {
                        load_dense_block(layers_[li], "layers." + std::to_string(li) + ".", false, bounce, kBounce, stream);
                    }
                }
                if (gi == ng - 1) {
                    d_final_norm_f32_ = upload_as_f32(st, "norm.weight", *arenas_[gi], bounce, kBounce, stream);
                    head_ = upload_exl3_linear(st, "head", *arenas_[gi], bounce, kBounce, stream,
                                               cfg_.hidden_size, cfg_.vocab_size);
                    for (int mi = 0; mi < n_mtp; ++mi) {
                        load_dense_block(mtp_layers_[mi], "mtp." + std::to_string(mi) + ".", true, bounce, kBounce, stream);
                    }
                }

                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                HF_CUDA_CHECK(cudaFreeHost(bounce));
                HF_CUDA_CHECK(cudaStreamDestroy(stream));
            });
        }
        for (auto& th : gpu_threads) th.join();
    }

    // Phase 2: Decide VRAM vs Host placement per GPU cleanly, reserving L0..L1 (100%) and MTP (100%) first
    if (opts.load_routed_experts) {
        std::vector<int> vram_target_per_layer(cfg_.num_hidden_layers, 0);
        // Priority 1: MTP experts (all 128 per MTP block on last GPU)
        size_t mtp_reserved_on_last = 0;
        for (int mi = 0; mi < n_mtp; ++mi) {
            mtp_reserved_on_last += static_cast<size_t>(mtp_layers_[mi].num_experts) * mtp_layers_[mi].expert_layout.total_bytes;
        }
        for (int gi = 0; gi < ng; ++gi) {
            size_t avail = arenas_[gi]->remaining();
            avail = static_cast<size_t>(static_cast<double>(avail) * std::clamp(opts.vram_experts_frac, 0.0, 1.0));
            if (gi == ng - 1) {
                avail = (avail > mtp_reserved_on_last) ? (avail - mtp_reserved_on_last) : 0;
            }
            std::vector<int> gpu_layers;
            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                if (layer_gpu_idx_[l] == gi) gpu_layers.push_back(l);
            }
            // Pin L0 and L1 100% in GPU 0 VRAM if space allows (accelerates Stage 1 massively)
            for (int l : gpu_layers) {
                if (l <= 1) {
                    const size_t full = static_cast<size_t>(layers_[l].num_experts) * layers_[l].expert_layout.total_bytes;
                    if (avail >= full) {
                        vram_target_per_layer[l] = layers_[l].num_experts;
                        avail -= full;
                    }
                }
            }
            // Distribute remaining VRAM proportionally across remaining layers on this GPU
            size_t rem_full_sum = 0;
            for (int l : gpu_layers) {
                if (vram_target_per_layer[l] < layers_[l].num_experts) {
                    rem_full_sum += static_cast<size_t>(layers_[l].num_experts) * layers_[l].expert_layout.total_bytes;
                }
            }
            for (int l : gpu_layers) {
                if (vram_target_per_layer[l] < layers_[l].num_experts && rem_full_sum > 0) {
                    const size_t eb = layers_[l].expert_layout.total_bytes;
                    const size_t share = static_cast<size_t>((static_cast<double>(avail) *
                        (static_cast<double>(layers_[l].num_experts) * eb)) / static_cast<double>(rem_full_sum));
                    int cnt = static_cast<int>(share / eb);
                    vram_target_per_layer[l] = std::min(cnt, layers_[l].num_experts);
                }
            }
        }

        // Pre-allocate VRAM expert slots in StaticGpuArena and compute Host cold-expert slab size
        std::vector<std::tuple<int, int, uint8_t*>> vram_jobs; // (layer_id or -1-mi, expert_id, vram_dst)
        struct HostJob { int layer_id; int exp_id; size_t slab_idx; size_t slab_off; };
        std::vector<HostJob> host_jobs;

        for (int mi = 0; mi < n_mtp; ++mi) {
            auto& mw = mtp_layers_[mi];
            const size_t eb = mw.expert_layout.total_bytes;
            for (int e = 0; e < mw.num_experts; ++e) {
                if (arenas_[ng - 1]->remaining() >= eb) {
                    uint8_t* dp = static_cast<uint8_t*>(arenas_[ng - 1]->alloc(eb, "mtp_expert", 256));
                    mw.expert_vram_ptrs[e] = dp;
                    vram_jobs.emplace_back(-1 - mi, e, dp);
                    ++vram_expert_count_;
                } else {
                    mw.expert_host_ptrs[e] = nullptr; // fallback handled below if ever > avail
                }
            }
        }

        // Split cold host allocation into <= 16 GiB slabs (up to 4 slabs max) to avoid giant contiguous HugePage mmap limits
        constexpr size_t kMaxSlabBytes = 2ULL << 30;
        std::vector<size_t> slab_sizes;
        std::vector<HostJob> pending_host;
        size_t cur_slab_bytes = 0;
        for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
            auto& lw = layers_[li];
            const size_t eb = lw.expert_layout.total_bytes;
            const int vcnt = vram_target_per_layer[li];
            for (int e = 0; e < lw.num_experts; ++e) {
                if (e < vcnt && arenas_[lw.gpu_idx]->remaining() >= eb) {
                    uint8_t* dp = static_cast<uint8_t*>(arenas_[lw.gpu_idx]->alloc(eb, "vram_expert", 256));
                    lw.expert_vram_ptrs[e] = dp;
                    vram_jobs.emplace_back(li, e, dp);
                    ++vram_expert_count_;
                } else {
                    if (cur_slab_bytes + eb > kMaxSlabBytes && cur_slab_bytes > 0) {
                        slab_sizes.push_back(cur_slab_bytes);
                        cur_slab_bytes = 0;
                    }
                    const size_t sidx = slab_sizes.size();
                    pending_host.push_back({li, e, sidx, cur_slab_bytes});
                    cur_slab_bytes += eb;
                    ++host_expert_count_;
                }
            }
        }
        if (cur_slab_bytes > 0) slab_sizes.push_back(cur_slab_bytes);

        std::vector<uint8_t*> slab_bases;
        for (size_t sb : slab_sizes) {
            slab_bases.push_back(static_cast<uint8_t*>(alloc_host_pinned_slab(sb)));
        }
        for (const auto& hj : pending_host) {
            layers_[hj.layer_id].expert_host_ptrs[hj.exp_id] = slab_bases[hj.slab_idx] + hj.slab_off;
        }

        // Parallel Copy Phase:
        // (a) GPU threads copy hot experts directly to VRAM
        std::vector<std::thread> copy_threads;
        for (int gi = 0; gi < ng; ++gi) {
            copy_threads.emplace_back([&, gi]() {
                HF_CUDA_CHECK(cudaSetDevice(gpus_[gi]));
                cudaStream_t stream = nullptr;
                HF_CUDA_CHECK(cudaStreamCreate(&stream));
                size_t max_eb = 16ULL << 20;
                for (const auto& lw : layers_) max_eb = std::max(max_eb, lw.expert_layout.total_bytes);
                for (const auto& mw : mtp_layers_) max_eb = std::max(max_eb, mw.expert_layout.total_bytes);
                uint8_t* bounce[2] = {nullptr, nullptr};
                cudaEvent_t ev[2] = {nullptr, nullptr};
                for (int b = 0; b < 2; ++b) {
                    HF_CUDA_CHECK(cudaHostAlloc(&bounce[b], max_eb, cudaHostAllocDefault));
                    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
                }
                int slot = 0;
                for (const auto& vj : vram_jobs) {
                    const int id = std::get<0>(vj);
                    const int e = std::get<1>(vj);
                    uint8_t* dst = std::get<2>(vj);
                    if (id >= 0 && layer_gpu_idx_[id] != gi) continue;
                    if (id < 0 && gi != ng - 1) continue;
                    HF_CUDA_CHECK(cudaEventSynchronize(ev[slot]));
                    const auto& lay = (id >= 0) ? layers_[id].expert_layout : mtp_layers_[-1 - id].expert_layout;
                    const std::string pfx = (id >= 0)
                        ? ("layers." + std::to_string(id) + ".ffn.experts." + std::to_string(e))
                        : ("mtp." + std::to_string(-1 - id) + ".ffn.experts." + std::to_string(e));
                    copy_expert_blob(st, pfx, lay, bounce[slot]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst, bounce[slot], lay.total_bytes, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaEventRecord(ev[slot], stream));
                    slot ^= 1;
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int b = 0; b < 2; ++b) {
                    HF_CUDA_CHECK(cudaEventDestroy(ev[b]));
                    HF_CUDA_CHECK(cudaFreeHost(bounce[b]));
                }
                HF_CUDA_CHECK(cudaStreamDestroy(stream));
            });
        }

        // (b) 16 CPU worker threads pack cold experts concurrently into pinned host slabs
        std::atomic<size_t> next_hj{0};
        const int n_cpu_workers = 16;
        std::vector<std::thread> host_threads;
        for (int ti = 0; ti < n_cpu_workers; ++ti) {
            host_threads.emplace_back([&]() {
                while (true) {
                    size_t idx = next_hj.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= pending_host.size()) break;
                    const auto& hj = pending_host[idx];
                    const auto& lw = layers_[hj.layer_id];
                    uint8_t* dst = const_cast<uint8_t*>(lw.expert_host_ptrs[hj.exp_id]);
                    copy_expert_blob(st, "layers." + std::to_string(hj.layer_id) + ".ffn.experts." +
                                     std::to_string(hj.exp_id), lw.expert_layout, dst);
                }
            });
        }

        for (auto& th : copy_threads) th.join();
        for (auto& th : host_threads) th.join();
    }

    for (auto& a : arenas_) a->freeze();

    if (opts.load_engram) {
        engram_reader_.open(model_dir, cfg_, opts.engram_io_threads, opts.engram_cache_rows);
    }

    swap_bounce_pin_.assign(ng, nullptr);
    if (opts.load_routed_experts && host_expert_count_ > 0 && vram_expert_count_ > 0) {
        size_t max_eb = 16ULL << 20;
        for (const auto& lw : layers_) max_eb = std::max(max_eb, lw.expert_layout.total_bytes);
        for (int gi = 0; gi < ng; ++gi) {
            HF_CUDA_CHECK(cudaSetDevice(gpus_[gi]));
            HF_CUDA_CHECK(cudaHostAlloc(&swap_bounce_pin_[gi], max_eb, cudaHostAllocDefault));
        }
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (opts.verbose) {
        std::fprintf(stderr,
            "[Dsv41Weights] Loaded across %d GPU(s) in %.2f s: VRAM=%.2f GiB, HostPinned=%.2f GiB, "
            "experts(VRAM=%zu, Host=%zu)\n",
            ng, sec,
            double(total_vram_used_bytes()) / double(1ULL << 30),
            double(total_host_pinned_bytes_) / double(1ULL << 30),
            vram_expert_count_, host_expert_count_);
    }
}

void Dsv41Weights::dequant_exl3_to_f16(const Exl3Linear& w, half* d_out_f16, cudaStream_t stream) {
    // Multiply W against identity [K, K] using launch_exl3_linear_prefill -> exact dequantized rows!
    const int K = w.in_features;
    const int N = w.out_features;
    half* d_eye = nullptr;
    void* d_scratch = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_eye, static_cast<size_t>(K) * K * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_scratch, 128ULL << 20));
    std::vector<half> h_eye(static_cast<size_t>(K) * K, __float2half(0.0f));
    for (int i = 0; i < K; ++i) h_eye[static_cast<size_t>(i) * K + i] = __float2half(1.0f);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_eye, h_eye.data(), h_eye.size() * sizeof(half), cudaMemcpyHostToDevice, stream));
    // Note: launch_exl3_linear outputs [M=K, N]; for row-major [N, K], tests compare y = x @ W.T directly.
    launch_exl3_linear(d_eye, d_scratch, w, nullptr, d_out_f16, K, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaFree(d_scratch));
    HF_CUDA_CHECK(cudaFree(d_eye));
    (void)N;
}

} // namespace dsv41
} // namespace hf
