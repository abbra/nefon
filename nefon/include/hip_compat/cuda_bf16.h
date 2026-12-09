#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__clang__)
#include <hip/hip_bf16.h>
using __nv_bfloat16  = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
#else
// Host-only GCC C++ translation units (e.g. http_server.cpp, main_serve.cpp) only
// reference __nv_bfloat16 pointers via engine.hpp; ROCm 7.2's amd_hip_bf16.h uses
// Clang-only __builtin_elementwise_* builtins, so provide a layout-identical struct.
struct alignas(2) __nv_bfloat16 {
    uint16_t x;
};
struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
};
#endif
