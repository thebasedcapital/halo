#include "halo_hdet1_cuda.hpp"
#include "hdet1_tables/hdet1_tables.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace halo::hdet1::intk {
namespace {

[[nodiscard]] bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

[[nodiscard]] std::string_view env_kernel_name() {
    if (const char* v = std::getenv("HALO_HDET1_KERNEL"); v != nullptr && v[0] != '\0') {
        return std::string_view(v);
    }
    if (const char* v = std::getenv("HDET1_KERNEL"); v != nullptr && v[0] != '\0') {
        return std::string_view(v);
    }
    return {};
}

// -1 = unset (follow env), 0 = explicitly disabled, 1 = explicitly enabled
std::atomic<int> g_cuda_override{-1};
std::atomic<bool> g_cuda_runtime_active{false};

#if defined(__linux__)

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = std::uint64_t;

constexpr CUresult kCudaSuccess = 0;
constexpr int kCuDevAttrMajor = 75;
constexpr int kCuDevAttrMinor = 76;
constexpr int kCuJitErrorLogBuffer = 5;
constexpr int kCuJitErrorLogBufferSizeBytes = 6;
constexpr unsigned int kCuMemHostAllocPortable = 0x01u;
constexpr unsigned int kCuStreamNonBlocking = 0x01u;

using FnCuInit = CUresult (*)(unsigned int);
using FnCuDeviceGetCount = CUresult (*)(int*);
using FnCuDeviceGet = CUresult (*)(CUdevice*, int);
using FnCuDeviceGetName = CUresult (*)(char*, int, CUdevice);
using FnCuDeviceGetAttribute = CUresult (*)(int*, int, CUdevice);
using FnCuCtxCreateV2 = CUresult (*)(CUcontext*, unsigned int, CUdevice);
using FnCuCtxSetCurrent = CUresult (*)(CUcontext);
using FnCuStreamCreate = CUresult (*)(CUstream*, unsigned int);
using FnCuStreamSynchronize = CUresult (*)(CUstream);
using FnCuModuleLoadDataEx = CUresult (*)(CUmodule*, const void*, unsigned int, int*, void**);
using FnCuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using FnCuMemAllocV2 = CUresult (*)(CUdeviceptr*, std::size_t);
using FnCuMemFreeV2 = CUresult (*)(CUdeviceptr);
using FnCuMemGetInfoV2 = CUresult (*)(std::size_t*, std::size_t*);
using FnCuMemHostAlloc = CUresult (*)(void**, std::size_t, unsigned int);
using FnCuMemFreeHost = CUresult (*)(void*);
using FnCuMemcpyHtoDV2 = CUresult (*)(CUdeviceptr, const void*, std::size_t);
using FnCuMemcpyHtoDAsyncV2 = CUresult (*)(CUdeviceptr, const void*, std::size_t, CUstream);
using FnCuMemcpyDtoHAsyncV2 = CUresult (*)(void*, CUdeviceptr, std::size_t, CUstream);
using FnCuLaunchKernel = CUresult (*)(CUfunction,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, CUstream, void**, void**);

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn& out) {
    void* sym = dlsym(lib, name);
    if (sym == nullptr) return false;
    static_assert(sizeof(Fn) == sizeof(void*));
    std::memcpy(&out, &sym, sizeof(Fn));
    return true;
}

// Emits a deterministic Q8_0 (is_q4=false) or packed 4-bit Q4_0 (is_q4=true)
// x Q16.15 dp4a kernel for `tile` tokens/thread and `sk` Split-K warps/CTA
// (sk=1 or sk=4). Q4_0 stores 8 signed 4-bit weights per uint32 (2x smaller
// VRAM & weight bandwidth) and sign-extends in 3 carry-free PTX instructions
// per quad; 100% bit-identical to scalar round_scaled_q8_24 on all int32 inputs.
void append_matvec_kernel_ptx(std::string& ptx, int tile, int sk, bool is_q4 = false) {
    const std::string tag =
        (is_q4 ? "q4_" : "") + std::string("t") + std::to_string(tile) + (sk > 1 ? ("_sk" + std::to_string(sk)) : "");
    const std::string entry =
        std::string(is_q4 ? "matvec_q4_dp4a_t" : "matvec_q8_dp4a_t") + std::to_string(tile) +
        (sk > 1 ? ("_sk" + std::to_string(sk)) : "");
    ptx += "\n.visible .entry " + entry + "(\n"
           "    .param .u64 p_qs,\n"
           "    .param .u64 p_sc,\n"
           "    .param .u64 p_xp,\n"
           "    .param .u64 p_mode,\n"
           "    .param .u64 p_y,\n"
           "    .param .u32 p_rows,\n"
           "    .param .u32 p_blocks,\n"
           "    .param .u32 p_t_base\n"
           ") {\n";
    if (sk > 1) {
        ptx += "    .shared .align 8 .b64 smem[" + std::to_string(sk * 32 * tile) + "];\n";
    }
    ptx += "    .reg .pred %p_oob, %p_loop, %p_inc, %p_i16, %p_i24, %p_i32, %p_wy0;\n"
           "    .reg .u32 %r_tid, %r_bid, %r_ntid, %r_wy, %row, %rows, %blocks, %b, %ty, %t_base, %t0, %mode;\n"
           "    .reg .b32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;\n";
    if (is_q4) {
        ptx += "    .reg .u32 %pw0, %pw1, %pw2, %pw3, %ut, %us;\n";
    }
    ptx += "    .reg .b32 %u0, %u1, %u2, %s3;\n"
           "    .reg .s32 %c0, %c1, %c2, %c3, %sc, %y32, %acc32;\n"
           "    .reg .u64 %pqs, %psc, %pxp, %pmode, %py, %rows_b, %qs_blk_stride, %xp_tok_stride, %mode_tok_stride;\n"
           "    .reg .u64 %row_off, %qs_ptr, %sc_ptr, %qp, %xp_base, %xp_cur, %mode_base, %mode_cur, %y_ptr, %t0_u64, %tmp_u64;\n"
           "    .reg .u64 %qs_step, %sc_step, %wy_u64, %sm_base, %sm_addr, %sm_off;\n"
           "    .reg .b64 %lo_u, %hi_u, %prod, %chk;\n"
           "    .reg .b64 %a0, %a1, %a2, %a3, %acc, %sc64, %lo, %hi, %f, %rem, %odd, %inc, %cl, %s_tmp;\n";
    ptx += "    .reg .b64 ";
    for (int k = 0; k < tile; ++k) {
        if (k > 0) ptx += ", ";
        ptx += "%sum" + std::to_string(k);
    }
    ptx += ";\n";

    ptx += "    ld.param.u64 %pqs, [p_qs];\n"
           "    ld.param.u64 %psc, [p_sc];\n"
           "    ld.param.u64 %pxp, [p_xp];\n"
           "    ld.param.u64 %pmode, [p_mode];\n"
           "    ld.param.u64 %py, [p_y];\n"
           "    ld.param.u32 %rows, [p_rows];\n"
           "    ld.param.u32 %blocks, [p_blocks];\n"
           "    ld.param.u32 %t_base, [p_t_base];\n"
           "    mov.u32 %r_tid, %tid.x;\n"
           "    mov.u32 %r_bid, %ctaid.x;\n"
           "    mov.u32 %r_ntid, %ntid.x;\n"
           "    mad.lo.u32 %row, %r_bid, %r_ntid, %r_tid;\n"
           "    setp.ge.u32 %p_oob, %row, %rows;\n";
    if (sk == 1) {
        ptx += "    @%p_oob bra L_EXIT_" + tag + ";\n";
    }
    ptx += "    mov.u32 %ty, %ctaid.y;\n"
           "    mul.lo.u32 %t0, %ty, " + std::to_string(tile) + ";\n"
           "    add.u32 %t0, %t0, %t_base;\n"
           "    mul.wide.u32 %rows_b, %rows, 4;\n"
           "    shl.b64 %qs_blk_stride, %rows_b, " + std::to_string(is_q4 ? 2 : 3) + ";\n"
           "    mul.wide.u32 %row_off, %row, 4;\n"
           "    mul.wide.u32 %xp_tok_stride, %blocks, 128;\n"
           "    cvt.u64.u32 %mode_tok_stride, %blocks;\n"
           "    cvt.u64.u32 %t0_u64, %t0;\n"
           "    mul.lo.u64 %tmp_u64, %t0_u64, %xp_tok_stride;\n"
           "    add.u64 %xp_base, %pxp, %tmp_u64;\n"
           "    mul.lo.u64 %tmp_u64, %t0_u64, %mode_tok_stride;\n"
           "    add.u64 %mode_base, %pmode, %tmp_u64;\n";
    for (int k = 0; k < tile; ++k) {
        ptx += "    mov.b64 %sum" + std::to_string(k) + ", 0;\n";
    }
    if (sk > 1) {
        ptx += "    mov.u32 %r_wy, %tid.y;\n"
               "    @%p_oob bra L_DONE_" + tag + ";\n"
               "    cvt.u64.u32 %wy_u64, %r_wy;\n"
               "    mul.lo.u64 %tmp_u64, %wy_u64, %qs_blk_stride;\n"
               "    add.u64 %qs_ptr, %pqs, %row_off;\n"
               "    add.u64 %qs_ptr, %qs_ptr, %tmp_u64;\n"
               "    mul.lo.u64 %tmp_u64, %wy_u64, %rows_b;\n"
               "    add.u64 %sc_ptr, %psc, %row_off;\n"
               "    add.u64 %sc_ptr, %sc_ptr, %tmp_u64;\n"
               "    shl.b64 %tmp_u64, %wy_u64, 7;\n"
               "    add.u64 %xp_base, %xp_base, %tmp_u64;\n"
               "    add.u64 %mode_base, %mode_base, %wy_u64;\n"
               "    mul.lo.u64 %qs_step, %qs_blk_stride, " + std::to_string(sk) + ";\n"
               "    mul.lo.u64 %sc_step, %rows_b, " + std::to_string(sk) + ";\n"
               "    mov.u32 %b, %r_wy;\n";
    } else {
        ptx += "    add.u64 %qs_ptr, %pqs, %row_off;\n"
               "    add.u64 %sc_ptr, %psc, %row_off;\n"
               "    mov.u64 %qs_step, %qs_blk_stride;\n"
               "    mov.u64 %sc_step, %rows_b;\n"
               "    mov.u32 %b, 0;\n";
    }

    ptx += "L_BLK_" + tag + ":\n"
           "    setp.ge.u32 %p_loop, %b, %blocks;\n"
           "    @%p_loop bra L_DONE_" + tag + ";\n"
           "    mov.u64 %qp, %qs_ptr;\n";
    if (is_q4) {
        ptx += "    ld.global.nc.u32 %pw0, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %pw1, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %pw2, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %pw3, [%qp];\n";
        for (int w = 0; w < 4; ++w) {
            const std::string pw = "%pw" + std::to_string(w);
            const std::string qlo = "%q" + std::to_string(2 * w);
            const std::string qhi = "%q" + std::to_string(2 * w + 1);
            ptx += "    and.b32 %ut, " + pw + ", 0x0f0f0f0f;\n"
                   "    and.b32 %us, %ut, 0x08080808;\n"
                   "    mad.lo.u32 " + qlo + ", %us, 0x1e, %ut;\n"
                   "    shr.u32 %ut, " + pw + ", 4;\n"
                   "    and.b32 %ut, %ut, 0x0f0f0f0f;\n"
                   "    and.b32 %us, %ut, 0x08080808;\n"
                   "    mad.lo.u32 " + qhi + ", %us, 0x1e, %ut;\n";
        }
    } else {
        ptx += "    ld.global.nc.u32 %q0, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q1, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q2, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q3, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q4, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q5, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q6, [%qp]; add.u64 %qp, %qp, %rows_b;\n"
               "    ld.global.nc.u32 %q7, [%qp];\n";
    }
    ptx += "    ld.global.nc.s32 %sc, [%sc_ptr];\n"
           "    mov.u64 %xp_cur, %xp_base;\n"
           "    mov.u64 %mode_cur, %mode_base;\n";

    for (int k = 0; k < tile; ++k) {
        const std::string ktag = tag + "_k" + std::to_string(k);
        ptx += "    ld.global.nc.u8 %mode, [%mode_cur];\n"
               "    setp.eq.u32 %p_i16, %mode, 2;\n"
               "    @!%p_i16 bra L_NOT16_" + ktag + ";\n"
               "    mov.s32 %c0, 0; mov.s32 %c1, 0;\n";
        for (int w = 0; w < 8; ++w) {
            const std::string wstr = std::to_string(w);
            const std::string off = std::to_string(w * 16);
            ptx += "    ld.global.nc.v2.u32 {%u0, %u1}, [%xp_cur+" + off + "];\n"
                   "    dp4a.s32.u32 %c0, %q" + wstr + ", %u0, %c0;\n"
                   "    dp4a.s32.s32 %c1, %q" + wstr + ", %u1, %c1;\n";
        }
        ptx += "    shl.b32 %c1, %c1, 8;\n"
               "    add.s32 %acc32, %c0, %c1;\n"
               "    mul.wide.s32 %prod, %acc32, %sc;\n"
               "    shr.s64 %f, %prod, 24;\n"
               "    and.b64 %rem, %prod, 0xffffff;\n"
               "    and.b64 %odd, %f, 1;\n"
               "    add.s64 %rem, %rem, %odd;\n"
               "    setp.gt.s64 %p_inc, %rem, 0x800000;\n"
               "    selp.s64 %inc, 1, 0, %p_inc;\n"
               "    add.s64 %f, %f, %inc;\n"
               "    add.s64 %sum" + std::to_string(k) + ", %sum" + std::to_string(k) + ", %f;\n"
               "    bra L_NEXT_" + ktag + ";\n"
               "L_NOT16_" + ktag + ":\n"
               "    setp.eq.u32 %p_i24, %mode, 1;\n"
               "    @!%p_i24 bra L_I32_" + ktag + ";\n"
               "    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0;\n";
        for (int w = 0; w < 8; ++w) {
            const std::string wstr = std::to_string(w);
            const std::string off = std::to_string(w * 16);
            ptx += "    ld.global.nc.v4.u32 {%u0, %u1, %u2, %s3}, [%xp_cur+" + off + "];\n"
                   "    dp4a.s32.u32 %c0, %q" + wstr + ", %u0, %c0;\n"
                   "    dp4a.s32.u32 %c1, %q" + wstr + ", %u1, %c1;\n"
                   "    dp4a.s32.s32 %c2, %q" + wstr + ", %u2, %c2;\n";
        }
        ptx += "    cvt.s64.s32 %a0, %c0;\n"
               "    cvt.s64.s32 %a1, %c1; shl.b64 %a1, %a1, 8; add.s64 %acc, %a0, %a1;\n"
               "    cvt.s64.s32 %a2, %c2; shl.b64 %a2, %a2, 16; add.s64 %acc, %acc, %a2;\n"
               "    bra L_SCALE_" + ktag + ";\n"
               "L_I32_" + ktag + ":\n"
               "    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;\n";
        for (int w = 0; w < 8; ++w) {
            const std::string wstr = std::to_string(w);
            const std::string off = std::to_string(w * 16);
            ptx += "    ld.global.nc.v4.u32 {%u0, %u1, %u2, %s3}, [%xp_cur+" + off + "];\n"
                   "    dp4a.s32.u32 %c0, %q" + wstr + ", %u0, %c0;\n"
                   "    dp4a.s32.u32 %c1, %q" + wstr + ", %u1, %c1;\n"
                   "    dp4a.s32.u32 %c2, %q" + wstr + ", %u2, %c2;\n"
                   "    dp4a.s32.s32 %c3, %q" + wstr + ", %s3, %c3;\n";
        }
        ptx += "    cvt.s64.s32 %a0, %c0;\n"
               "    cvt.s64.s32 %a1, %c1; shl.b64 %a1, %a1, 8; add.s64 %acc, %a0, %a1;\n"
               "    cvt.s64.s32 %a2, %c2; shl.b64 %a2, %a2, 16; add.s64 %acc, %acc, %a2;\n"
               "    cvt.s64.s32 %a3, %c3; shl.b64 %a3, %a3, 24; add.s64 %acc, %acc, %a3;\n"
               "L_SCALE_" + ktag + ":\n"
               "    cvt.s32.s64 %acc32, %acc;\n"
               "    cvt.s64.s32 %chk, %acc32;\n"
               "    setp.eq.s64 %p_i32, %chk, %acc;\n"
               "    @!%p_i32 bra L_WIDE_" + ktag + ";\n"
               "    mul.wide.s32 %prod, %acc32, %sc;\n"
               "    shr.s64 %f, %prod, 24;\n"
               "    and.b64 %rem, %prod, 0xffffff;\n"
               "    and.b64 %odd, %f, 1;\n"
               "    add.s64 %rem, %rem, %odd;\n"
               "    setp.gt.s64 %p_inc, %rem, 0x800000;\n"
               "    selp.s64 %inc, 1, 0, %p_inc;\n"
               "    add.s64 %f, %f, %inc;\n"
               "    add.s64 %sum" + std::to_string(k) + ", %sum" + std::to_string(k) + ", %f;\n"
               "    bra L_NEXT_" + ktag + ";\n"
               "L_WIDE_" + ktag + ":\n"
               "    cvt.s64.s32 %sc64, %sc;\n"
               "    mul.lo.s64 %lo, %acc, %sc64;\n"
               "    mul.hi.s64 %hi, %acc, %sc64;\n"
               "    shr.u64 %lo_u, %lo, 24;\n"
               "    shl.b64 %hi_u, %hi, 40;\n"
               "    or.b64 %f, %hi_u, %lo_u;\n"
               "    and.b64 %rem, %lo, 0xffffff;\n"
               "    and.b64 %odd, %f, 1;\n"
               "    add.s64 %rem, %rem, %odd;\n"
               "    setp.gt.s64 %p_inc, %rem, 0x800000;\n"
               "    selp.s64 %inc, 1, 0, %p_inc;\n"
               "    add.s64 %f, %f, %inc;\n"
               "    add.s64 %sum" + std::to_string(k) + ", %sum" + std::to_string(k) + ", %f;\n"
               "L_NEXT_" + ktag + ":\n";
        if (k + 1 < tile) {
            ptx += "    add.u64 %xp_cur, %xp_cur, %xp_tok_stride;\n"
                   "    add.u64 %mode_cur, %mode_cur, %mode_tok_stride;\n";
        }
    }

    ptx += "    add.u64 %qs_ptr, %qs_ptr, %qs_step;\n"
           "    add.u64 %sc_ptr, %sc_ptr, %sc_step;\n"
           "    add.u64 %xp_base, %xp_base, " + std::to_string(128 * sk) + ";\n"
           "    add.u64 %mode_base, %mode_base, " + std::to_string(sk) + ";\n"
           "    add.u32 %b, %b, " + std::to_string(sk) + ";\n"
           "    bra L_BLK_" + tag + ";\n"
           "L_DONE_" + tag + ":\n";

    if (sk > 1) {
        ptx += "    mov.u64 %sm_base, smem;\n"
               "    mul.wide.u32 %tmp_u64, %r_wy, " + std::to_string(32 * tile * 8) + ";\n"
               "    mul.wide.u32 %sm_off, %r_tid, " + std::to_string(tile * 8) + ";\n"
               "    add.u64 %sm_addr, %sm_base, %tmp_u64;\n"
               "    add.u64 %sm_addr, %sm_addr, %sm_off;\n";
        for (int k = 0; k < tile; ++k) {
            ptx += "    st.shared.b64 [%sm_addr+" + std::to_string(k * 8) + "], %sum" + std::to_string(k) + ";\n";
        }
        ptx += "    bar.sync 0;\n"
               "    setp.eq.u32 %p_wy0, %r_wy, 0;\n"
               "    @!%p_wy0 bra L_EXIT_" + tag + ";\n"
               "    @%p_oob bra L_EXIT_" + tag + ";\n"
               "    add.u64 %sm_addr, %sm_base, %sm_off;\n";
        for (int s = 1; s < sk; ++s) {
            const int soff = s * 32 * tile * 8;
            for (int k = 0; k < tile; ++k) {
                ptx += "    ld.shared.b64 %s_tmp, [%sm_addr+" + std::to_string(soff + k * 8) + "];\n"
                       "    add.s64 %sum" + std::to_string(k) + ", %sum" + std::to_string(k) + ", %s_tmp;\n";
            }
        }
    }

    ptx += "    mul.lo.u64 %tmp_u64, %t0_u64, %rows_b;\n"
           "    add.u64 %y_ptr, %py, %tmp_u64;\n"
           "    add.u64 %y_ptr, %y_ptr, %row_off;\n";
    for (int k = 0; k < tile; ++k) {
        ptx += "    min.s64 %cl, %sum" + std::to_string(k) + ", 2147483647;\n"
               "    max.s64 %cl, %cl, -2147483648;\n"
               "    cvt.s32.s64 %y32, %cl;\n"
               "    st.global.s32 [%y_ptr], %y32;\n";
        if (k + 1 < tile) {
            ptx += "    add.u64 %y_ptr, %y_ptr, %rows_b;\n";
        }
    }
    ptx += "L_EXIT_" + tag + ":\n"
           "    ret;\n"
           "}\n";
}

void append_resident_layer_kernels_ptx(std::string& ptx) {
    // 1. Exact 128-bit RMSNorm Q16.15 -> Q16.15 (handles hidden norm, output norm, and per-head QK-Norm).
    // Grid: (num_vecs, 1, 1), Block: (64, 1, 1).
    // Vec v reads x + (v / heads_per_slot) * x_slot_stride + (v % heads_per_slot) * n
    // and writes y at the matching offset (allowing in-place QK-Norm on strided QKV!).
    ptx += R"(
.visible .entry rmsnorm_q16_15_batched(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u32 p_n,
    .param .u32 p_x_slot_stride,
    .param .u32 p_x_slot_off,
    .param .u32 p_y_slot_stride,
    .param .u32 p_y_slot_off,
    .param .u32 p_heads_per_slot,
    .param .s32 p_eps
) {
    .shared .align 8 .u64 s_lo[64];
    .shared .align 8 .u64 s_hi[64];
    .shared .align 8 .u64 s_inv[1];
    .reg .pred %p_loop, %p_act, %p_t0, %p_eps, %p_z, %p_hi0, %p_div, %p_ge, %p_sq, %p_inc;
    .reg .u32 %r_tid, %vec, %slot, %hidx, %n, %xs, %xoff, %ys, %yoff, %hps, %i, %stride, %sh, %lz, %cnt;
    .reg .s32 %eps, %xi, %yi, %abs_x, %wi;
    .reg .u32 %abs_u, %bit_top;
    .reg .u64 %px, %pw, %py, %x_base, %y_base, %addr, %tmp, %lo, %hi, %olo, %ohi, %sq;
    .reg .u64 %n64, %mean, %r, %q, %bit, %out, %rem_sq, %try, %rms, %inv, %eps64;
    .reg .b64 %x64, %w64, %inv_b, %plo, %phi, %lo_u, %hi_u, %f, %rem, %odd, %inc, %prod, %cl;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %pw, [p_w];
    ld.param.u64 %py, [p_y];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %xs, [p_x_slot_stride];
    ld.param.u32 %xoff, [p_x_slot_off];
    ld.param.u32 %ys, [p_y_slot_stride];
    ld.param.u32 %yoff, [p_y_slot_off];
    ld.param.u32 %hps, [p_heads_per_slot];
    ld.param.s32 %eps, [p_eps];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %vec, %ctaid.x;
    div.u32 %slot, %vec, %hps;
    rem.u32 %hidx, %vec, %hps;

    mul.wide.u32 %tmp, %slot, %xs;
    mad.wide.u32 %tmp, %hidx, %n, %tmp;
    cvt.u64.u32 %addr, %xoff;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %x_base, %px, %tmp;

    mul.wide.u32 %tmp, %slot, %ys;
    mad.wide.u32 %tmp, %hidx, %n, %tmp;
    cvt.u64.u32 %addr, %yoff;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %y_base, %py, %tmp;

    mov.u64 %lo, 0;
    mov.u64 %hi, 0;
    mov.u32 %i, %r_tid;
L_RMS_SUM:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_RMS_SUM_DONE;
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %x_base, %tmp;
    ld.global.s32 %xi, [%addr];
    abs.s32 %abs_x, %xi;
    mov.b32 %abs_u, %abs_x;
    mul.wide.u32 %sq, %abs_u, %abs_u;
    add.cc.u64 %lo, %lo, %sq;
    addc.u64 %hi, %hi, 0;
    add.u32 %i, %i, 64;
    bra L_RMS_SUM;
L_RMS_SUM_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_lo; add.u64 %addr, %addr, %tmp; st.shared.u64 [%addr], %lo;
    mov.u64 %addr, s_hi; add.u64 %addr, %addr, %tmp; st.shared.u64 [%addr], %hi;
    bar.sync 0;

    mov.u32 %stride, 32;
L_RMS_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_RMS_RED_DONE;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_RMS_RED_SYNC;
    add.u32 %i, %r_tid, %stride;
    mul.wide.u32 %tmp, %i, 8;
    mov.u64 %addr, s_lo; add.u64 %addr, %addr, %tmp; ld.shared.u64 %olo, [%addr];
    mov.u64 %addr, s_hi; add.u64 %addr, %addr, %tmp; ld.shared.u64 %ohi, [%addr];
    add.cc.u64 %lo, %lo, %olo;
    addc.u64 %hi, %hi, %ohi;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_lo; add.u64 %addr, %addr, %tmp; st.shared.u64 [%addr], %lo;
    mov.u64 %addr, s_hi; add.u64 %addr, %addr, %tmp; st.shared.u64 [%addr], %hi;
L_RMS_RED_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_RMS_RED;
L_RMS_RED_DONE:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_RMS_BCAST;
    cvt.u64.u32 %n64, %n;
    setp.eq.u64 %p_hi0, %hi, 0;
    @!%p_hi0 bra L_RMS_DIV128;
    div.u64 %mean, %lo, %n64;
    bra L_RMS_MEAN_READY;
L_RMS_DIV128:
    mov.u64 %r, %hi;
    mov.u64 %q, 0;
    mov.u32 %cnt, 64;
L_RMS_DIV_LOOP:
    setp.eq.u32 %p_div, %cnt, 0;
    @%p_div bra L_RMS_DIV_END;
    shr.u64 %tmp, %lo, 63;
    shl.b64 %r, %r, 1;
    or.b64 %r, %r, %tmp;
    shl.b64 %lo, %lo, 1;
    shl.b64 %q, %q, 1;
    setp.ge.u64 %p_ge, %r, %n64;
    @%p_ge sub.u64 %r, %r, %n64;
    @%p_ge or.b64 %q, %q, 1;
    sub.u32 %cnt, %cnt, 1;
    bra L_RMS_DIV_LOOP;
L_RMS_DIV_END:
    mov.u64 %mean, %q;
L_RMS_MEAN_READY:
    setp.gt.s32 %p_eps, %eps, 0;
    @!%p_eps bra L_RMS_NO_EPS;
    cvt.u64.u32 %eps64, %eps;
    shl.b64 %eps64, %eps64, 6;
    add.u64 %mean, %mean, %eps64;
L_RMS_NO_EPS:
    setp.eq.u64 %p_z, %mean, 0;
    @%p_z mov.u64 %mean, 1;

    clz.b64 %lz, %mean;
    sub.u32 %sh, 63, %lz;
    and.b32 %sh, %sh, 0xfffffffe;
    mov.u64 %bit, 1;
    shl.b64 %bit, %bit, %sh;
    mov.u64 %out, 0;
    mov.u64 %rem_sq, %mean;
L_RMS_SQRT:
    setp.eq.u64 %p_sq, %bit, 0;
    @%p_sq bra L_RMS_SQRT_DONE;
    add.u64 %try, %out, %bit;
    setp.ge.u64 %p_ge, %rem_sq, %try;
    shr.u64 %out, %out, 1;
    @%p_ge sub.u64 %rem_sq, %rem_sq, %try;
    @%p_ge add.u64 %out, %out, %bit;
    shr.u64 %bit, %bit, 2;
    bra L_RMS_SQRT;
L_RMS_SQRT_DONE:
    max.u64 %rms, %out, 1;
    mov.u64 %tmp, 35184372088832;
    div.u64 %inv, %tmp, %rms;
    st.shared.u64 [s_inv], %inv;
L_RMS_BCAST:
    bar.sync 0;
    ld.shared.u64 %inv, [s_inv];
    mov.b64 %inv_b, %inv;
    mov.u32 %i, %r_tid;
L_RMS_OUT:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_RMS_EXIT;
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %x_base, %tmp;
    ld.global.s32 %xi, [%addr];
    cvt.s64.s32 %x64, %xi;
    mul.lo.s64 %plo, %x64, %inv_b;
    mul.hi.s64 %phi, %x64, %inv_b;
    shr.u64 %lo_u, %plo, 30;
    shl.b64 %hi_u, %phi, 34;
    or.b64 %f, %hi_u, %lo_u;
    and.b64 %rem, %plo, 0x3fffffff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x20000000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;

    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %pw, %tmp;
    ld.global.nc.s32 %wi, [%addr];
    cvt.s64.s32 %w64, %wi;
    mul.lo.s64 %plo, %f, %w64;
    mul.hi.s64 %phi, %f, %w64;
    shr.u64 %lo_u, %plo, 12;
    shl.b64 %hi_u, %phi, 52;
    or.b64 %f, %hi_u, %lo_u;
    and.b64 %rem, %plo, 0xfff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x800;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;

    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %yi, %cl;
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %y_base, %tmp;
    st.global.s32 [%addr], %yi;
    add.u32 %i, %i, 64;
    bra L_RMS_OUT;
L_RMS_EXIT:
    ret;
}

// 2. Fused Q/K RoPE + K/V cache write.
// Grid: (total_slots, 1, 1), Block: (128, 1, 1).
// K cache & V cache layout: [batch][kv_heads][max_ctx][head_dim] (int32).
.visible .entry rope_and_kv_write_batched(
    .param .u64 p_qkv,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_lanes,
    .param .u64 p_pos,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u32 p_q_dim,
    .param .u32 p_kv_dim,
    .param .u32 p_qkv_dim,
    .param .u32 p_heads,
    .param .u32 p_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_max_ctx,
    .param .u32 p_neox
) {
    .reg .pred %p_loop, %p_inc, %p_neox;
    .reg .u32 %r_tid, %slot, %lane, %pos, %q_dim, %kv_dim, %qkv_dim, %heads, %kv_heads, %hd, %half_hd, %max_ctx, %neox;
    .reg .u32 %q_pairs, %k_pairs, %idx, %h, %pair, %d0, %d1, %kh, %d;
    .reg .s32 %x0, %x1, %y0, %y1, %vval;
    .reg .s16 %c16, %s16;
    .reg .u64 %pqkv, %pcos, %psin, %planes, %ppos, %pkc, %pvc, %tmp, %addr, %addr1, %q_base, %k_base, %v_base, %rc_row, %rs_row, %pair_step_b;
    .reg .b64 %x0_64, %x1_64, %c64, %s64, %t0, %t1, %r0, %r1, %f, %rem, %odd, %inc, %cl;

    ld.param.u64 %pqkv, [p_qkv];
    ld.param.u64 %pcos, [p_cos];
    ld.param.u64 %psin, [p_sin];
    ld.param.u64 %planes, [p_lanes];
    ld.param.u64 %ppos, [p_pos];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u32 %q_dim, [p_q_dim];
    ld.param.u32 %kv_dim, [p_kv_dim];
    ld.param.u32 %qkv_dim, [p_qkv_dim];
    ld.param.u32 %heads, [p_heads];
    ld.param.u32 %kv_heads, [p_kv_heads];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_ctx, [p_max_ctx];
    ld.param.u32 %neox, [p_neox];
    setp.ne.u32 %p_neox, %neox, 0;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %slot, %ctaid.x;
    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %planes, %tmp; ld.global.nc.u32 %lane, [%addr];
    add.u64 %addr, %ppos, %tmp;   ld.global.nc.u32 %pos, [%addr];

    mul.wide.u32 %tmp, %slot, %qkv_dim;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %q_base, %pqkv, %tmp;
    mul.wide.u32 %tmp, %q_dim, 4;
    add.u64 %k_base, %q_base, %tmp;
    mul.wide.u32 %tmp, %kv_dim, 4;
    add.u64 %v_base, %k_base, %tmp;

    shr.u32 %half_hd, %hd, 1;
    @%p_neox mul.wide.u32 %pair_step_b, %half_hd, 4;
    @!%p_neox mov.u64 %pair_step_b, 4;
    mul.wide.u32 %tmp, %pos, %half_hd;
    shl.b64 %tmp, %tmp, 1;
    add.u64 %rc_row, %pcos, %tmp;
    add.u64 %rs_row, %psin, %tmp;

    // Q RoPE in-place
    mul.lo.u32 %q_pairs, %heads, %half_hd;
    mov.u32 %idx, %r_tid;
L_ROPE_Q:
    setp.ge.u32 %p_loop, %idx, %q_pairs;
    @%p_loop bra L_ROPE_K_INIT;
    div.u32 %h, %idx, %half_hd;
    rem.u32 %pair, %idx, %half_hd;
    mul.wide.u32 %tmp, %pair, 2;
    add.u64 %addr, %rc_row, %tmp; ld.global.nc.s16 %c16, [%addr]; cvt.s64.s16 %c64, %c16;
    add.u64 %addr, %rs_row, %tmp; ld.global.nc.s16 %s16, [%addr]; cvt.s64.s16 %s64, %s16;
    mul.lo.u32 %d0, %h, %hd;
    @%p_neox add.u32 %d0, %d0, %pair;
    @!%p_neox mad.lo.u32 %d0, %pair, 2, %d0;
    mul.wide.u32 %tmp, %d0, 4;
    add.u64 %addr, %q_base, %tmp;
    add.u64 %addr1, %addr, %pair_step_b;
    ld.global.s32 %x0, [%addr];
    ld.global.s32 %x1, [%addr1];
    cvt.s64.s32 %x0_64, %x0;
    cvt.s64.s32 %x1_64, %x1;

    mul.lo.s64 %t0, %x0_64, %c64;
    mul.lo.s64 %t1, %x1_64, %s64;
    sub.s64 %r0, %t0, %t1;
    shr.s64 %f, %r0, 14;
    and.b64 %rem, %r0, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y0, %cl;

    mul.lo.s64 %t0, %x0_64, %s64;
    mul.lo.s64 %t1, %x1_64, %c64;
    add.s64 %r1, %t0, %t1;
    shr.s64 %f, %r1, 14;
    and.b64 %rem, %r1, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y1, %cl;

    st.global.s32 [%addr], %y0;
    st.global.s32 [%addr1], %y1;
    add.u32 %idx, %idx, 128;
    bra L_ROPE_Q;

L_ROPE_K_INIT:
    mul.lo.u32 %k_pairs, %kv_heads, %half_hd;
    mov.u32 %idx, %r_tid;
L_ROPE_K:
    setp.ge.u32 %p_loop, %idx, %k_pairs;
    @%p_loop bra L_WRITE_V_INIT;
    div.u32 %kh, %idx, %half_hd;
    rem.u32 %pair, %idx, %half_hd;
    mul.wide.u32 %tmp, %pair, 2;
    add.u64 %addr, %rc_row, %tmp; ld.global.nc.s16 %c16, [%addr]; cvt.s64.s16 %c64, %c16;
    add.u64 %addr, %rs_row, %tmp; ld.global.nc.s16 %s16, [%addr]; cvt.s64.s16 %s64, %s16;
    mul.lo.u32 %d0, %kh, %hd;
    @%p_neox add.u32 %d0, %d0, %pair;
    @!%p_neox mad.lo.u32 %d0, %pair, 2, %d0;
    mul.wide.u32 %tmp, %d0, 4;
    add.u64 %addr, %k_base, %tmp;
    add.u64 %addr1, %addr, %pair_step_b;
    ld.global.s32 %x0, [%addr];
    ld.global.s32 %x1, [%addr1];
    cvt.s64.s32 %x0_64, %x0;
    cvt.s64.s32 %x1_64, %x1;

    mul.lo.s64 %t0, %x0_64, %c64;
    mul.lo.s64 %t1, %x1_64, %s64;
    sub.s64 %r0, %t0, %t1;
    shr.s64 %f, %r0, 14;
    and.b64 %rem, %r0, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y0, %cl;

    mul.lo.s64 %t0, %x0_64, %s64;
    mul.lo.s64 %t1, %x1_64, %c64;
    add.s64 %r1, %t0, %t1;
    shr.s64 %f, %r1, 14;
    and.b64 %rem, %r1, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y1, %cl;

    // Write directly into K cache: ((lane * kv_heads + kh) * max_ctx + pos) * hd + {pair or 2*pair}
    mad.lo.u32 %d1, %lane, %kv_heads, %kh;
    mul.wide.u32 %tmp, %d1, %max_ctx;
    cvt.u64.u32 %addr, %pos;
    add.u64 %tmp, %tmp, %addr;
    cvt.u64.u32 %addr, %hd;
    mul.lo.u64 %tmp, %tmp, %addr;
    @%p_neox mov.u32 %d1, %pair;
    @!%p_neox shl.b32 %d1, %pair, 1;
    cvt.u64.u32 %addr, %d1;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %addr, %pkc, %tmp;
    add.u64 %addr1, %addr, %pair_step_b;
    st.global.s32 [%addr], %y0;
    st.global.s32 [%addr1], %y1;
    add.u32 %idx, %idx, 128;
    bra L_ROPE_K;

L_WRITE_V_INIT:
    mov.u32 %idx, %r_tid;
L_WRITE_V:
    setp.ge.u32 %p_loop, %idx, %kv_dim;
    @%p_loop bra L_ROPE_EXIT;
    div.u32 %kh, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    mul.wide.u32 %tmp, %idx, 4;
    add.u64 %addr, %v_base, %tmp;
    ld.global.s32 %vval, [%addr];
    mad.lo.u32 %d1, %lane, %kv_heads, %kh;
    mul.wide.u32 %tmp, %d1, %max_ctx;
    cvt.u64.u32 %addr, %pos;
    add.u64 %tmp, %tmp, %addr;
    cvt.u64.u32 %addr, %hd;
    mul.lo.u64 %tmp, %tmp, %addr;
    cvt.u64.u32 %addr, %d;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %addr, %pvc, %tmp;
    st.global.s32 [%addr], %vval;
    add.u32 %idx, %idx, 128;
    bra L_WRITE_V;
L_ROPE_EXIT:
    ret;
}

// 3. Exact 128-bit integer GQA attention (supports head_dim=64 and head_dim=128).
// Grid: (heads, total_slots, 1), Block: (128, 1, 1).
// Dynamic shared memory:
//   [0 .. 511]       : s_q[128] (int32)
//   [512 .. 1535]    : s_red0[128] (u64 / s32 scratch)
//   [1536 .. 2559]   : s_red1[128] (u64 scratch)
//   [2560 .. ...]    : s_sw[max_ctx] (int32 scores -> uint32 weights in-place)
.extern .shared .align 8 .b8 dyn_smem[];

.visible .entry attention_gqa_batched(
    .param .u64 p_qkv,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_lanes,
    .param .u64 p_pos,
    .param .u64 p_exp2_tbl,
    .param .u64 p_ctx,
    .param .u32 p_dim,
    .param .u32 p_qkv_dim,
    .param .u32 p_kv_heads,
    .param .u32 p_gqa_group,
    .param .u32 p_head_dim,
    .param .u32 p_max_ctx,
    .param .s32 p_scale_log2e
) {
    .reg .pred %p_loop, %p_act, %p_l0, %p_t0, %p_inc, %p_tail, %p_w0, %p_hd64, %p_hi, %p_neg, %p_hi0, %p_div, %p_ge;
    .reg .u32 %r_tid, %head, %slot, %lane, %pos, %seq_len, %dim, %qkv_dim, %kv_heads, %gqa, %hd, %max_ctx, %kh;
    .reg .u32 %warp, %wlane, %t, %d, %t_lane, %t_stride, %stride, %cnt, %sh_off;
    .reg .u32 %lo0, %lo1, %hi0, %hi1, %olo0, %olo1, %ohi0, %ohi1, %w_u32, %tail_u32;
    .reg .s32 %qval, %kval, %vval, %sc, %max_s, %s0, %s1, %s2, %s3, %scale_log2e, %out_i32;
    .reg .u64 %pqkv, %pkc, %pvc, %planes, %ppos, %pexp, %pctx;
    .reg .u64 %sm_q, %sm_r0, %sm_r1, %sm_sw, %tmp, %addr, %q_base, %k_head_base, %v_head_base, %ctx_base;
    .reg .u64 %acc_lo, %o_lo, %w_sum, %local_ws, %r, %q_u64, %half_ws;
    .reg .b64 %p64, %prod_hi, %acc_hi, %o_hi, %lo_u, %hi_u, %f, %rem, %odd, %inc, %cl;
    .reg .b64 %delta, %fine, %idx64, %w0_64, %w1_64, %diff, %frac, %prod, %scale64, %res64;

    ld.param.u64 %pqkv, [p_qkv];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %planes, [p_lanes];
    ld.param.u64 %ppos, [p_pos];
    ld.param.u64 %pexp, [p_exp2_tbl];
    ld.param.u64 %pctx, [p_ctx];
    ld.param.u32 %dim, [p_dim];
    ld.param.u32 %qkv_dim, [p_qkv_dim];
    ld.param.u32 %kv_heads, [p_kv_heads];
    ld.param.u32 %gqa, [p_gqa_group];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_ctx, [p_max_ctx];
    ld.param.s32 %scale_log2e, [p_scale_log2e];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %head, %ctaid.x;
    mov.u32 %slot, %ctaid.y;
    div.u32 %kh, %head, %gqa;

    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %planes, %tmp; ld.global.nc.u32 %lane, [%addr];
    add.u64 %addr, %ppos, %tmp;   ld.global.nc.u32 %pos, [%addr];
    add.u32 %seq_len, %pos, 1;

    mov.u64 %sm_q, dyn_smem;
    add.u64 %sm_r0, %sm_q, 512;
    add.u64 %sm_r1, %sm_q, 1536;
    add.u64 %sm_sw, %sm_q, 2560;

    // Load Q[slot, head, 0..hd-1] into sm_q
    mul.wide.u32 %tmp, %slot, %qkv_dim;
    mad.wide.u32 %tmp, %head, %hd, %tmp;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %q_base, %pqkv, %tmp;
    setp.lt.u32 %p_act, %r_tid, %hd;
    @!%p_act bra L_ATTN_Q_SYNC;
    mul.wide.u32 %tmp, %r_tid, 4;
    add.u64 %addr, %q_base, %tmp;
    ld.global.s32 %qval, [%addr];
    add.u64 %addr, %sm_q, %tmp;
    st.shared.s32 [%addr], %qval;
L_ATTN_Q_SYNC:
    bar.sync 0;

    // Base pointers for K and V cache of (lane, kh)
    mad.lo.u32 %d, %lane, %kv_heads, %kh;
    mul.wide.u32 %tmp, %d, %max_ctx;
    cvt.u64.u32 %addr, %hd;
    mul.lo.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %k_head_base, %pkc, %tmp;
    add.u64 %v_head_base, %pvc, %tmp;

    // Phase 1: Warp-coalesced exact 128-bit Q.K scores
    shr.u32 %warp, %r_tid, 5;
    and.b32 %wlane, %r_tid, 31;
    mov.s32 %max_s, -2147483648;
    mov.u32 %t, %warp;
L_ATTN_SCORE:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_ATTN_SCORE_DONE;
    mov.u64 %acc_lo, 0;
    mov.b64 %acc_hi, 0;
    mul.wide.u32 %tmp, %t, %hd;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %addr, %k_head_base, %tmp;
    mov.u32 %d, %wlane;
L_ATTN_DOT:
    setp.ge.u32 %p_act, %d, %hd;
    @%p_act bra L_ATTN_DOT_DONE;
    mul.wide.u32 %tmp, %d, 4;
    add.u64 %p64, %sm_q, %tmp; ld.shared.s32 %qval, [%p64];
    add.u64 %p64, %addr, %tmp; ld.global.nc.s32 %kval, [%p64];
    mul.wide.s32 %p64, %qval, %kval;
    shr.s64 %prod_hi, %p64, 63;
    add.cc.u64 %acc_lo, %acc_lo, %p64;
    addc.s64 %acc_hi, %acc_hi, %prod_hi;
    add.u32 %d, %d, 32;
    bra L_ATTN_DOT;
L_ATTN_DOT_DONE:
    // Warp butterfly 128-bit sum reduction across 32 lanes
    mov.u32 %sh_off, 16;
L_ATTN_WRED:
    setp.eq.u32 %p_act, %sh_off, 0;
    @%p_act bra L_ATTN_WRED_DONE;
    mov.b64 {%lo0, %lo1}, %acc_lo;
    mov.b64 {%hi0, %hi1}, %acc_hi;
    shfl.sync.bfly.b32 %olo0, %lo0, %sh_off, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, %sh_off, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi0, %hi0, %sh_off, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi1, %hi1, %sh_off, 0x1f, 0xffffffff;
    mov.b64 %o_lo, {%olo0, %olo1};
    mov.b64 %o_hi, {%ohi0, %ohi1};
    add.cc.u64 %acc_lo, %acc_lo, %o_lo;
    addc.s64 %acc_hi, %acc_hi, %o_hi;
    shr.u32 %sh_off, %sh_off, 1;
    bra L_ATTN_WRED;
L_ATTN_WRED_DONE:
    setp.eq.u32 %p_l0, %wlane, 0;
    @!%p_l0 bra L_ATTN_SCORE_NEXT;
    shr.u64 %lo_u, %acc_lo, 18;
    shl.b64 %hi_u, %acc_hi, 46;
    or.b64 %f, %hi_u, %lo_u;
    and.b64 %rem, %acc_lo, 0x3ffff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x20000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %sc, %cl;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    st.shared.s32 [%addr], %sc;
    max.s32 %max_s, %max_s, %sc;
L_ATTN_SCORE_NEXT:
    add.u32 %t, %t, 4;
    bra L_ATTN_SCORE;

L_ATTN_SCORE_DONE:
    setp.eq.u32 %p_l0, %wlane, 0;
    @!%p_l0 bra L_ATTN_MAX_SYNC;
    mul.wide.u32 %tmp, %warp, 4;
    add.u64 %addr, %sm_r0, %tmp;
    st.shared.s32 [%addr], %max_s;
L_ATTN_MAX_SYNC:
    bar.sync 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_ATTN_MAX_BCAST;
    ld.shared.s32 %s0, [%sm_r0];
    ld.shared.s32 %s1, [%sm_r0+4];
    ld.shared.s32 %s2, [%sm_r0+8];
    ld.shared.s32 %s3, [%sm_r0+12];
    max.s32 %s0, %s0, %s1;
    max.s32 %s2, %s2, %s3;
    max.s32 %s0, %s0, %s2;
    st.shared.s32 [%sm_r0], %s0;
L_ATTN_MAX_BCAST:
    bar.sync 0;
    ld.shared.s32 %max_s, [%sm_r0];
    bar.sync 0;

    // Phase 2: Exact exp2 Q0.30 weights & w_sum
    add.u64 %addr, %pexp, 16380;
    ld.global.nc.u32 %tail_u32, [%addr];
    max.u32 %tail_u32, %tail_u32, 1;
    cvt.s64.s32 %scale64, %scale_log2e;
    mov.u64 %local_ws, 0;
    mov.u32 %t, %r_tid;
L_ATTN_EXP:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_ATTN_EXP_DONE;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    ld.shared.s32 %sc, [%addr];
    cvt.s64.s32 %f, %max_s;
    cvt.s64.s32 %cl, %sc;
    sub.s64 %delta, %f, %cl;
    mul.lo.s64 %fine, %delta, %scale64;
    shr.s64 %idx64, %fine, 23;
    setp.ge.s64 %p_tail, %idx64, 4095;
    @!%p_tail bra L_ATTN_INTERP;
    mov.u32 %w_u32, %tail_u32;
    bra L_ATTN_W_STORE;
L_ATTN_INTERP:
    shl.b64 %p64, %idx64, 2;
    add.u64 %p64, %pexp, %p64;
    ld.global.nc.s32 %s0, [%p64];
    ld.global.nc.s32 %s1, [%p64+4];
    cvt.s64.s32 %w0_64, %s0;
    cvt.s64.s32 %w1_64, %s1;
    sub.s64 %diff, %w0_64, %w1_64;
    and.b64 %frac, %fine, 0x7fffff;
    mul.lo.s64 %prod, %diff, %frac;
    shr.s64 %f, %prod, 23;
    and.b64 %rem, %prod, 0x7fffff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x400000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    sub.s64 %f, %w0_64, %f;
    cvt.u32.u64 %w_u32, %f;
    setp.eq.u32 %p_w0, %w_u32, 0;
    @%p_w0 mov.u32 %w_u32, 1;
L_ATTN_W_STORE:
    st.shared.u32 [%addr], %w_u32;
    cvt.u64.u32 %tmp, %w_u32;
    add.u64 %local_ws, %local_ws, %tmp;
    add.u32 %t, %t, 128;
    bra L_ATTN_EXP;
L_ATTN_EXP_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    add.u64 %addr, %sm_r0, %tmp;
    st.shared.u64 [%addr], %local_ws;
    bar.sync 0;

    mov.u32 %stride, 64;
L_ATTN_WS_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_ATTN_WS_DONE;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_ATTN_WS_SYNC;
    add.u32 %d, %r_tid, %stride;
    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; ld.shared.u64 %o_lo, [%addr];
    add.u64 %local_ws, %local_ws, %o_lo;
    mul.wide.u32 %tmp, %r_tid, 8;
    add.u64 %addr, %sm_r0, %tmp; st.shared.u64 [%addr], %local_ws;
L_ATTN_WS_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_ATTN_WS_RED;
L_ATTN_WS_DONE:
    ld.shared.u64 %w_sum, [%sm_r0];
    bar.sync 0;

    // Phase 3: Exact 128-bit weighted V average + truncating division
    // For hd=64: t_stride=2, d=tid&63, t_lane=tid>>6. For hd=128: t_stride=1, d=tid, t_lane=0.
    setp.eq.u32 %p_hd64, %hd, 64;
    @%p_hd64 and.b32 %d, %r_tid, 63;
    @%p_hd64 shr.u32 %t_lane, %r_tid, 6;
    @%p_hd64 mov.u32 %t_stride, 2;
    @!%p_hd64 mov.u32 %d, %r_tid;
    @!%p_hd64 mov.u32 %t_lane, 0;
    @!%p_hd64 mov.u32 %t_stride, 1;

    mov.u64 %acc_lo, 0;
    mov.b64 %acc_hi, 0;
    mov.u32 %t, %t_lane;
L_ATTN_V:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_ATTN_V_DONE;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    ld.shared.s32 %s0, [%addr];
    mul.wide.u32 %tmp, %t, %hd;
    cvt.u64.u32 %addr, %d;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %addr, %v_head_base, %tmp;
    ld.global.nc.s32 %vval, [%addr];
    mul.wide.s32 %p64, %s0, %vval;
    shr.s64 %prod_hi, %p64, 63;
    add.cc.u64 %acc_lo, %acc_lo, %p64;
    addc.s64 %acc_hi, %acc_hi, %prod_hi;
    add.u32 %t, %t, %t_stride;
    bra L_ATTN_V;
L_ATTN_V_DONE:
    @!%p_hd64 bra L_ATTN_DIV;
    setp.ge.u32 %p_hi, %r_tid, 64;
    @!%p_hi bra L_ATTN_V_SYNC;
    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; st.shared.u64 [%addr], %acc_lo;
    add.u64 %addr, %sm_r1, %tmp; st.shared.b64 [%addr], %acc_hi;
L_ATTN_V_SYNC:
    bar.sync 0;
    @%p_hi bra L_ATTN_EXIT;
    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; ld.shared.u64 %o_lo, [%addr];
    add.u64 %addr, %sm_r1, %tmp; ld.shared.b64 %o_hi, [%addr];
    add.cc.u64 %acc_lo, %acc_lo, %o_lo;
    addc.s64 %acc_hi, %acc_hi, %o_hi;

L_ATTN_DIV:
    shr.u64 %half_ws, %w_sum, 1;
    add.cc.u64 %acc_lo, %acc_lo, %half_ws;
    addc.s64 %acc_hi, %acc_hi, 0;

    setp.lt.s64 %p_neg, %acc_hi, 0;
    @!%p_neg bra L_ATTN_POS;
    not.b64 %acc_lo, %acc_lo;
    not.b64 %acc_hi, %acc_hi;
    add.cc.u64 %acc_lo, %acc_lo, 1;
    addc.u64 %acc_hi, %acc_hi, 0;
L_ATTN_POS:
    setp.eq.u64 %p_hi0, %acc_hi, 0;
    @!%p_hi0 bra L_ATTN_DIV128;
    div.u64 %q_u64, %acc_lo, %w_sum;
    bra L_ATTN_SIGN;
L_ATTN_DIV128:
    mov.u64 %r, %acc_hi;
    mov.u64 %q_u64, 0;
    mov.u32 %cnt, 64;
L_ATTN_DIV_LOOP:
    setp.eq.u32 %p_div, %cnt, 0;
    @%p_div bra L_ATTN_SIGN;
    shr.u64 %tmp, %acc_lo, 63;
    shl.b64 %r, %r, 1;
    or.b64 %r, %r, %tmp;
    shl.b64 %acc_lo, %acc_lo, 1;
    shl.b64 %q_u64, %q_u64, 1;
    setp.ge.u64 %p_ge, %r, %w_sum;
    @%p_ge sub.u64 %r, %r, %w_sum;
    @%p_ge or.b64 %q_u64, %q_u64, 1;
    sub.u32 %cnt, %cnt, 1;
    bra L_ATTN_DIV_LOOP;
L_ATTN_SIGN:
    mov.b64 %res64, %q_u64;
    @%p_neg neg.s64 %res64, %res64;
    min.s64 %cl, %res64, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %out_i32, %cl;

    mul.wide.u32 %tmp, %slot, %dim;
    mad.wide.u32 %tmp, %head, %hd, %tmp;
    cvt.u64.u32 %addr, %d;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %ctx_base, %pctx, %tmp;
    st.global.s32 [%ctx_base], %out_i32;
L_ATTN_EXIT:
    ret;
}

// 4. Residual saturating addition: dst[i] = sat_i32((s64)dst[i] + (s64)src[i]).
.visible .entry add_sat_q16_15_batched(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_total
) {
    .reg .pred %p_oob;
    .reg .u32 %r_tid, %r_bid, %r_ntid, %idx, %n;
    .reg .s32 %a, %b, %out;
    .reg .u64 %pdst, %psrc, %off, %ad, %as;
    .reg .b64 %a64, %b64, %s64, %cl;
    ld.param.u64 %pdst, [p_dst];
    ld.param.u64 %psrc, [p_src];
    ld.param.u32 %n, [p_total];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_bid, %r_ntid, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob bra L_ADD_EXIT;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ad, %pdst, %off;
    add.u64 %as, %psrc, %off;
    ld.global.s32 %a, [%ad];
    ld.global.s32 %b, [%as];
    cvt.s64.s32 %a64, %a;
    cvt.s64.s32 %b64, %b;
    add.s64 %s64, %a64, %b64;
    min.s64 %cl, %s64, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %out, %cl;
    st.global.s32 [%ad], %out;
L_ADD_EXIT:
    ret;
}

// 5. Exact SiLU(gate) * up in Q16.15 from fused gate_up[slot][2*ffn] -> out[slot][ffn].
.visible .entry silu_mul_q16_15_batched(
    .param .u64 p_gate_up,
    .param .u64 p_silu_tbl,
    .param .u64 p_out,
    .param .u32 p_ffn,
    .param .u32 p_slots,
    .param .s32 p_min_out
) {
    .reg .pred %p_oob, %p_le, %p_ge, %p_last, %p_inc;
    .reg .u32 %r_tid, %r_bid, %r_ntid, %idx, %ffn, %slots, %total, %slot, %col, %tidx;
    .reg .s32 %g, %u, %min_out, %silu_i32, %lo32, %hi32, %out32, %base;
    .reg .u64 %pgu, %ptbl, %pout, %tmp, %addr;
    .reg .b64 %lo64, %hi64, %rem, %diff, %prod, %f, %odd, %inc, %cl, %u64, %s64;

    ld.param.u64 %pgu, [p_gate_up];
    ld.param.u64 %ptbl, [p_silu_tbl];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %ffn, [p_ffn];
    ld.param.u32 %slots, [p_slots];
    ld.param.s32 %min_out, [p_min_out];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_bid, %r_ntid, %r_tid;
    mul.lo.u32 %total, %slots, %ffn;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob bra L_SILU_EXIT;

    div.u32 %slot, %idx, %ffn;
    rem.u32 %col, %idx, %ffn;
    mul.wide.u32 %tmp, %slot, %ffn;
    shl.b64 %tmp, %tmp, 1;
    cvt.u64.u32 %addr, %col;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %addr, %pgu, %tmp;
    ld.global.s32 %g, [%addr];
    mul.wide.u32 %tmp, %ffn, 4;
    add.u64 %addr, %addr, %tmp;
    ld.global.s32 %u, [%addr];

    setp.le.s32 %p_le, %g, -262144;
    @!%p_le bra L_SILU_CHK_HI;
    mov.s32 %silu_i32, %min_out;
    bra L_SILU_MUL;
L_SILU_CHK_HI:
    setp.ge.s32 %p_ge, %g, 262144;
    @!%p_ge bra L_SILU_LUT;
    mov.s32 %silu_i32, %g;
    bra L_SILU_MUL;
L_SILU_LUT:
    shr.s32 %base, %g, 7;
    add.s32 %base, %base, 2048;
    mov.b32 %tidx, %base;
    mul.wide.u32 %tmp, %tidx, 4;
    add.u64 %addr, %ptbl, %tmp;
    ld.global.nc.s32 %lo32, [%addr];
    cvt.s64.s32 %lo64, %lo32;
    setp.eq.u32 %p_last, %tidx, 4095;
    @%p_last mov.b64 %hi64, 1073741824;
    @!%p_last ld.global.nc.s32 %hi32, [%addr+4];
    @!%p_last cvt.s64.s32 %hi64, %hi32;
    cvt.s64.s32 %rem, %g;
    and.b64 %rem, %rem, 127;
    sub.s64 %diff, %hi64, %lo64;
    mul.lo.s64 %prod, %diff, %rem;
    shr.s64 %f, %prod, 7;
    and.b64 %rem, %prod, 127;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 64;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    add.s64 %prod, %lo64, %f;

    shr.s64 %f, %prod, 12;
    and.b64 %rem, %prod, 0xfff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x800;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %silu_i32, %cl;

L_SILU_MUL:
    cvt.s64.s32 %s64, %silu_i32;
    cvt.s64.s32 %u64, %u;
    mul.lo.s64 %prod, %s64, %u64;
    shr.s64 %f, %prod, 15;
    and.b64 %rem, %prod, 0x7fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x4000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %out32, %cl;

    mul.wide.u32 %tmp, %idx, 4;
    add.u64 %addr, %pout, %tmp;
    st.global.s32 [%addr], %out32;
L_SILU_EXIT:
    ret;
}

// 6. GPU-resident BpeCanonMask::fill_banned(prev_tok, out_banned[slot], n).
// Grid: (total_slots, 1, 1), Block: (256, 1, 1).
// Requires mask_vocab == n.
.visible .entry v4_fill_banned_batched(
    .param .u64 p_prev_toks,
    .param .u64 p_static_ban,
    .param .u64 p_ms_ban,
    .param .u64 p_u_ms_end,
    .param .u64 p_u_accept,
    .param .u64 p_rsp_beg,
    .param .u64 p_rsp_nodes,
    .param .u64 p_lc_beg,
    .param .u64 p_lc_entries,
    .param .u64 p_out_banned,
    .param .u64 p_out_valid_n,
    .param .u32 p_n,
    .param .u32 p_static_cnt,
    .param .u32 p_ms_cnt
) {
    .reg .pred %p_ge0, %p_lt, %p_in, %p_dyn, %p_ms, %p_loop, %p_t0, %p_m0, %p_rloop, %p_cloop, %p_brk, %p_hit, %p_vok, %p_b0;
    .reg .u32 %r_tid, %slot, %n, %scnt, %mcnt, %u, %sb, %ms_flag, %base_ban, %i, %bval, %mask_u, %rbeg, %rend, %ridx;
    .reg .u32 %sym, %cbeg, %cend, %cidx, %vpack, %v, %tmp32, %valid_n, %one32;
    .reg .s32 %pt, %crank, %erank;
    .reg .u64 %p_pt, %p_sban, %p_mban, %p_umse, %p_uacc, %p_rb, %p_rn, %p_lb, %p_le, %p_ob, %p_ov;
    .reg .u64 %src_ban, %dst_ban, %tmp, %addr;

    ld.param.u64 %p_pt, [p_prev_toks];
    ld.param.u64 %p_sban, [p_static_ban];
    ld.param.u64 %p_mban, [p_ms_ban];
    ld.param.u64 %p_umse, [p_u_ms_end];
    ld.param.u64 %p_uacc, [p_u_accept];
    ld.param.u64 %p_rb, [p_rsp_beg];
    ld.param.u64 %p_rn, [p_rsp_nodes];
    ld.param.u64 %p_lb, [p_lc_beg];
    ld.param.u64 %p_le, [p_lc_entries];
    ld.param.u64 %p_ob, [p_out_banned];
    ld.param.u64 %p_ov, [p_out_valid_n];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %scnt, [p_static_cnt];
    ld.param.u32 %mcnt, [p_ms_cnt];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %slot, %ctaid.x;
    mov.u32 %one32, 1;

    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %p_pt, %tmp;
    ld.global.nc.s32 %pt, [%addr];

    setp.ge.s32 %p_ge0, %pt, 0;
    mov.b32 %u, %pt;
    setp.lt.u32 %p_lt, %u, %n;
    and.pred %p_in, %p_ge0, %p_lt;
    mov.u32 %sb, 1;
    @%p_in cvt.u64.u32 %tmp, %u;
    @%p_in add.u64 %addr, %p_sban, %tmp;
    @%p_in ld.global.nc.u8 %sb, [%addr];
    setp.eq.u32 %p_dyn, %sb, 0;

    mov.u32 %ms_flag, 0;
    @%p_dyn cvt.u64.u32 %tmp, %u;
    @%p_dyn add.u64 %addr, %p_umse, %tmp;
    @%p_dyn ld.global.nc.u8 %ms_flag, [%addr];
    setp.ne.u32 %p_ms, %ms_flag, 0;

    selp.u64 %src_ban, %p_mban, %p_sban, %p_ms;
    selp.u32 %base_ban, %mcnt, %scnt, %p_ms;

    mul.wide.u32 %tmp, %slot, %n;
    add.u64 %dst_ban, %p_ob, %tmp;

    mov.u32 %i, %r_tid;
L_FB_COPY:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_FB_COPY_DONE;
    cvt.u64.u32 %tmp, %i;
    add.u64 %addr, %src_ban, %tmp;
    ld.global.nc.u8 %bval, [%addr];
    add.u64 %addr, %dst_ban, %tmp;
    st.global.u8 [%addr], %bval;
    add.u32 %i, %i, 256;
    bra L_FB_COPY;
L_FB_COPY_DONE:
    bar.sync 0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_FB_EXIT;
    @!%p_dyn bra L_FB_STORE_VALID;

    cvt.u64.u32 %tmp, %u;
    add.u64 %addr, %p_uacc, %tmp;
    ld.global.nc.u8 %mask_u, [%addr];
    shl.b32 %mask_u, %mask_u, 24;
    setp.eq.u32 %p_m0, %mask_u, 0;
    @%p_m0 bra L_FB_STORE_VALID;

    mul.wide.u32 %tmp, %u, 4;
    add.u64 %addr, %p_rb, %tmp;
    ld.global.nc.u32 %rbeg, [%addr];
    ld.global.nc.u32 %rend, [%addr+4];
    mov.u32 %ridx, %rbeg;
L_FB_RLOOP:
    setp.ge.u32 %p_rloop, %ridx, %rend;
    @%p_rloop bra L_FB_STORE_VALID;
    mul.wide.u32 %tmp, %ridx, 8;
    add.u64 %addr, %p_rn, %tmp;
    ld.global.nc.u32 %sym, [%addr];
    ld.global.nc.s32 %crank, [%addr+4];

    mul.wide.u32 %tmp, %sym, 4;
    add.u64 %addr, %p_lb, %tmp;
    ld.global.nc.u32 %cbeg, [%addr];
    ld.global.nc.u32 %cend, [%addr+4];
    mov.u32 %cidx, %cbeg;
L_FB_CLOOP:
    setp.ge.u32 %p_cloop, %cidx, %cend;
    @%p_cloop bra L_FB_RNEXT;
    mul.wide.u32 %tmp, %cidx, 8;
    add.u64 %addr, %p_le, %tmp;
    ld.global.nc.s32 %erank, [%addr];
    setp.ge.s32 %p_brk, %erank, %crank;
    @%p_brk bra L_FB_RNEXT;
    ld.global.nc.u32 %vpack, [%addr+4];
    and.b32 %tmp32, %vpack, %mask_u;
    setp.ne.u32 %p_hit, %tmp32, 0;
    @!%p_hit bra L_FB_CNEXT;
    and.b32 %v, %vpack, 0x00ffffff;
    setp.lt.u32 %p_vok, %v, %n;
    @!%p_vok bra L_FB_CNEXT;
    cvt.u64.u32 %tmp, %v;
    add.u64 %addr, %dst_ban, %tmp;
    ld.global.u8 %bval, [%addr];
    setp.eq.u32 %p_b0, %bval, 0;
    @!%p_b0 bra L_FB_CNEXT;
    st.global.u8 [%addr], %one32;
    add.u32 %base_ban, %base_ban, 1;
L_FB_CNEXT:
    add.u32 %cidx, %cidx, 1;
    bra L_FB_CLOOP;
L_FB_RNEXT:
    add.u32 %ridx, %ridx, 1;
    bra L_FB_RLOOP;

L_FB_STORE_VALID:
    sub.u32 %valid_n, %n, %base_ban;
    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %p_ov, %tmp;
    st.global.u32 [%addr], %valid_n;
L_FB_EXIT:
    ret;
}

// 7. Exact GPU-resident v4 softmax + largest-remainder radix narrowing + encode/decode symbol coding.
// Bit-identical to CPU logits_to_freqs_q16_15_v4_masked + RansEncoder/RansDecoder.
// Grid: (total_slots, 1, 1), Block: (256, 1, 1).
.visible .entry v4_logits_to_interval_batched(
    .param .u64 p_logits,
    .param .u64 p_banned,
    .param .u64 p_valid_n,
    .param .u64 p_exp2_tbl,
    .param .u64 p_freq_tmp,
    .param .u64 p_rem_tmp,
    .param .u64 p_inputs,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_freq_total,
    .param .u32 p_decode_mode
) {
    .shared .align 8 .u32 s_hist[256];
    .shared .align 8 .u64 s_bmin[256];
    .shared .align 8 .u64 s_bmax[256];
    .shared .align 8 .u64 s_red[256];
    .shared .align 8 .u64 s_sc[8];

    .reg .pred %p_ban_en, %p_loop, %p_b, %p_act, %p_t0, %p_z, %p_inc, %p_w0, %p_k0, %p_kall;
    .reg .pred %p_eq, %p_lo0, %p_r0, %p_inrng, %p_ge, %p_dec, %p_gt, %p_f0, %p_sh, %p_l31, %p_hit, %p_found;
    .reg .u32 %r_tid, %slot, %n, %ftot, %dmode, %valid_n, %i, %bval, %stride, %w_u32, %sh32, %lz, %bits, %b, %cnt;
    .reg .u32 %loc_z, %dummy32, %in_val, %loc_ties, %oth_ties, %ties_before, %tneed32, %lo32, %tf, %t_add;
    .reg .u32 %warp, %wlane, %base, %idx, %f_nt, %is_eq, %f_scan, %eq_scan, %sh_tmp, %f_tot, %eq_tot;
    .reg .u32 %run_bgt, %run_ties, %ties_excl, %tie_inc, %lo_idx, %freq_idx, %hi_idx, %chunk_hi, %tmp32, %zero32, %one32;
    .reg .s32 %lmax, %x, %omax, %maxv, %w0_32, %w1_32, %bi;
    .reg .u64 %plog, %pban, %pvn, %pexp, %pfreq, %prem, %pin, %pout;
    .reg .u64 %log_base, %ban_base, %freq_base, %rem_base, %out_base, %addr, %tmp, %dummy64, %zero64, %max64;
    .reg .u64 %loc_ws, %ws, %pool, %w64, %prod_u, %add_u, %rem_u, %loc_add, %k_u, %lo_val, %hi_val, %rem_need;
    .reg .u64 %span, %r, %above, %next_above, %thresh, %tneed, %loc_sum, %oth_sum, %delta_u, %fine_u, %idx64_u, %ibits_u, %sidx_u;
    .reg .b64 %a64, %b64, %delta, %w0, %w1, %diff, %frac, %prod, %f, %rem_b, %odd, %inc, %interp;

    ld.param.u64 %plog, [p_logits];
    ld.param.u64 %pban, [p_banned];
    ld.param.u64 %pvn, [p_valid_n];
    ld.param.u64 %pexp, [p_exp2_tbl];
    ld.param.u64 %pfreq, [p_freq_tmp];
    ld.param.u64 %prem, [p_rem_tmp];
    ld.param.u64 %pin, [p_inputs];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %ftot, [p_freq_total];
    ld.param.u32 %dmode, [p_decode_mode];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %slot, %ctaid.x;
    mov.u32 %zero32, 0;
    mov.u32 %one32, 1;
    mov.u64 %zero64, 0;
    mov.u64 %max64, 0xffffffffffffffff;
    setp.ne.u64 %p_ban_en, %pban, 0;
    setp.eq.u32 %p_t0, %r_tid, 0;

    mul.wide.u32 %tmp, %slot, %n;
    add.u64 %ban_base, %pban, %tmp;
    shl.b64 %addr, %tmp, 2;
    add.u64 %log_base, %plog, %addr;
    add.u64 %freq_base, %pfreq, %addr;
    shl.b64 %addr, %tmp, 3;
    add.u64 %rem_base, %prem, %addr;

    mul.wide.u32 %tmp, %slot, 12;
    add.u64 %out_base, %pout, %tmp;
    @%p_t0 st.global.u32 [%out_base], %zero32;
    @%p_t0 st.global.u32 [%out_base+4], %zero32;
    @%p_t0 st.global.u32 [%out_base+8], %zero32;

    mov.u32 %valid_n, %n;
    setp.ne.u64 %p_b, %pvn, 0;
    @%p_b mul.wide.u32 %tmp, %slot, 4;
    @%p_b add.u64 %addr, %pvn, %tmp;
    @%p_b ld.global.nc.u32 %valid_n, [%addr];

    // Pass 1: Max unbanned logit
    mov.s32 %lmax, -2147483648;
    mov.u32 %i, %r_tid;
L_V4_MAX:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_V4_MAX_DONE;
    @!%p_ban_en bra L_V4_MAX_LD;
    cvt.u64.u32 %tmp, %i;
    add.u64 %addr, %ban_base, %tmp;
    ld.global.u8 %bval, [%addr];
    setp.ne.u32 %p_b, %bval, 0;
    @%p_b bra L_V4_MAX_NEXT;
L_V4_MAX_LD:
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %log_base, %tmp;
    ld.global.s32 %x, [%addr];
    max.s32 %lmax, %lmax, %x;
L_V4_MAX_NEXT:
    add.u32 %i, %i, 256;
    bra L_V4_MAX;
L_V4_MAX_DONE:
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.s32 [%addr], %lmax;
    bar.sync 0;

    mov.u32 %stride, 128;
L_V4_MAX_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_V4_MAX_BCAST;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_V4_MAX_RSYNC;
    add.u32 %i, %r_tid, %stride;
    mul.wide.u32 %tmp, %i, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    ld.shared.s32 %omax, [%addr];
    max.s32 %lmax, %lmax, %omax;
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.s32 [%addr], %lmax;
L_V4_MAX_RSYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_V4_MAX_RED;
L_V4_MAX_BCAST:
    ld.shared.s32 %maxv, [s_hist];
    bar.sync 0;

    // Pass 2: Exact v4 exp2 weights & weight_sum
    mov.u64 %loc_ws, 0;
    mov.u32 %i, %r_tid;
L_V4_W:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_V4_W_DONE;
    @!%p_ban_en bra L_V4_W_CALC;
    cvt.u64.u32 %tmp, %i;
    add.u64 %addr, %ban_base, %tmp;
    ld.global.u8 %bval, [%addr];
    setp.ne.u32 %p_b, %bval, 0;
    @!%p_b bra L_V4_W_CALC;
    mov.u32 %w_u32, 0;
    bra L_V4_W_STORE;
L_V4_W_CALC:
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %log_base, %tmp;
    ld.global.s32 %x, [%addr];
    cvt.s64.s32 %a64, %maxv;
    cvt.s64.s32 %b64, %x;
    sub.s64 %delta, %a64, %b64;
    mov.b64 %delta_u, %delta;
    mul.lo.u64 %fine_u, %delta_u, 94548;
    shr.u64 %idx64_u, %fine_u, 23;
    shr.u64 %ibits_u, %idx64_u, 8;
    setp.ge.u64 %p_z, %ibits_u, 30;
    @!%p_z bra L_V4_W_INTERP;
    mov.u32 %w_u32, 0;
    bra L_V4_W_STORE;
L_V4_W_INTERP:
    and.b64 %sidx_u, %idx64_u, 255;
    shl.b64 %tmp, %sidx_u, 2;
    add.u64 %addr, %pexp, %tmp;
    ld.global.nc.s32 %w0_32, [%addr];
    ld.global.nc.s32 %w1_32, [%addr+4];
    cvt.s64.s32 %w0, %w0_32;
    cvt.s64.s32 %w1, %w1_32;
    sub.s64 %diff, %w0, %w1;
    and.b64 %frac, %fine_u, 0x7fffff;
    mul.lo.s64 %prod, %diff, %frac;
    shr.s64 %f, %prod, 23;
    and.b64 %rem_b, %prod, 0x7fffff;
    and.b64 %odd, %f, 1;
    add.s64 %rem_b, %rem_b, %odd;
    setp.gt.s64 %p_inc, %rem_b, 0x400000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    sub.s64 %interp, %w0, %f;
    setp.le.s64 %p_z, %interp, 0;
    @%p_z mov.u32 %w_u32, 0;
    @!%p_z cvt.u32.u64 %sh32, %ibits_u;
    @!%p_z shr.u64 %interp, %interp, %sh32;
    @!%p_z cvt.u32.u64 %w_u32, %interp;
L_V4_W_STORE:
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %freq_base, %tmp;
    st.global.u32 [%addr], %w_u32;
    cvt.u64.u32 %tmp, %w_u32;
    add.u64 %loc_ws, %loc_ws, %tmp;
    add.u32 %i, %i, 256;
    bra L_V4_W;
L_V4_W_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_ws;
    bar.sync 0;

    mov.u32 %stride, 128;
L_V4_WS_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_V4_WS_BCAST;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_V4_WS_SYNC;
    add.u32 %i, %r_tid, %stride;
    mul.wide.u32 %tmp, %i, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %tmp, [%addr];
    add.u64 %loc_ws, %loc_ws, %tmp;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_ws;
L_V4_WS_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_V4_WS_RED;
L_V4_WS_BCAST:
    @%p_t0 setp.eq.u64 %p_z, %loc_ws, 0;
    @%p_t0 selp.u64 %ws, 1, %loc_ws, %p_z;
    @%p_t0 st.shared.u64 [s_sc], %ws;
    bar.sync 0;
    ld.shared.u64 %ws, [s_sc];

    // Pass 3: Base freqs (0 if banned, 1+add if unbanned), exact remainders, used_add sum
    cvt.u64.u32 %pool, %ftot;
    cvt.u64.u32 %tmp, %valid_n;
    sub.u64 %pool, %pool, %tmp;
    mov.u64 %loc_add, 0;
    mov.u32 %i, %r_tid;
L_V4_DIV:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_V4_DIV_DONE;
    @!%p_ban_en bra L_V4_DIV_UNBAN;
    cvt.u64.u32 %tmp, %i;
    add.u64 %addr, %ban_base, %tmp;
    ld.global.u8 %bval, [%addr];
    setp.ne.u32 %p_b, %bval, 0;
    @!%p_b bra L_V4_DIV_UNBAN;
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %freq_base, %tmp;
    st.global.u32 [%addr], %zero32;
    mul.wide.u32 %tmp, %i, 8;
    add.u64 %addr, %rem_base, %tmp;
    st.global.u64 [%addr], %zero64;
    bra L_V4_DIV_NEXT;
L_V4_DIV_UNBAN:
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %freq_base, %tmp;
    ld.global.u32 %w_u32, [%addr];
    setp.eq.u32 %p_w0, %w_u32, 0;
    @!%p_w0 bra L_V4_DIV_NZ;
    st.global.u32 [%addr], %one32;
    mul.wide.u32 %tmp, %i, 8;
    add.u64 %addr, %rem_base, %tmp;
    st.global.u64 [%addr], %zero64;
    bra L_V4_DIV_NEXT;
L_V4_DIV_NZ:
    cvt.u64.u32 %w64, %w_u32;
    mul.lo.u64 %prod_u, %w64, %pool;
    div.u64 %add_u, %prod_u, %ws;
    mul.lo.u64 %tmp, %add_u, %ws;
    sub.u64 %rem_u, %prod_u, %tmp;
    cvt.u32.u64 %tmp32, %add_u;
    add.u32 %tmp32, %tmp32, 1;
    st.global.u32 [%addr], %tmp32;
    mul.wide.u32 %tmp, %i, 8;
    add.u64 %addr, %rem_base, %tmp;
    st.global.u64 [%addr], %rem_u;
    add.u64 %loc_add, %loc_add, %add_u;
L_V4_DIV_NEXT:
    add.u32 %i, %i, 256;
    bra L_V4_DIV;
L_V4_DIV_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_add;
    bar.sync 0;

    mov.u32 %stride, 128;
L_V4_ADD_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_V4_ADD_BCAST;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_V4_ADD_SYNC;
    add.u32 %i, %r_tid, %stride;
    mul.wide.u32 %tmp, %i, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %tmp, [%addr];
    add.u64 %loc_add, %loc_add, %tmp;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_add;
L_V4_ADD_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_V4_ADD_RED;
L_V4_ADD_BCAST:
    @%p_t0 sub.u64 %k_u, %pool, %loc_add;
    @%p_t0 st.shared.u64 [s_sc+8], %k_u;
    bar.sync 0;
    ld.shared.u64 %k_u, [s_sc+8];

    // Pass 4: Exact multi-round 256-bucket radix narrowing for (thresh, tneed)
    setp.eq.u64 %p_k0, %k_u, 0;
    @!%p_k0 bra L_V4_CHK_KALL;
    mov.u64 %thresh, 0xffffffffffffffff;
    mov.u64 %tneed, 0;
    bra L_V4_PASS5;
L_V4_CHK_KALL:
    cvt.u64.u32 %tmp, %valid_n;
    setp.ge.u64 %p_kall, %k_u, %tmp;
    @!%p_kall bra L_V4_RADIX_INIT;
    mov.u64 %thresh, 0;
    mov.u64 %tneed, %tmp;
    bra L_V4_PASS5;

L_V4_RADIX_INIT:
    mov.u64 %lo_val, 0;
    sub.u64 %hi_val, %ws, 1;
    mov.u64 %rem_need, %k_u;

L_V4_RADIX_LOOP:
    setp.eq.u64 %p_eq, %lo_val, %hi_val;
    @%p_eq bra L_V4_RADIX_DONE;

    sub.u64 %span, %hi_val, %lo_val;
    clz.b64 %lz, %span;
    sub.u32 %bits, 64, %lz;
    setp.gt.u32 %p_gt, %bits, 8;
    @%p_gt sub.u32 %sh32, %bits, 8;
    @!%p_gt mov.u32 %sh32, 0;

    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.u32 [%addr], %zero32;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_bmin; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %max64;
    mov.u64 %addr, s_bmax; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %zero64;
    bar.sync 0;

    setp.eq.u64 %p_lo0, %lo_val, 0;
    mov.u32 %loc_z, 0;
    mov.u32 %i, %r_tid;
L_V4_HIST:
    setp.ge.u32 %p_loop, %i, %n;
    @%p_loop bra L_V4_HIST_FLUSH;
    // base_freq == 0 iff banned
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %freq_base, %tmp;
    ld.global.u32 %tmp32, [%addr];
    setp.eq.u32 %p_f0, %tmp32, 0;
    @%p_f0 bra L_V4_HIST_NEXT;

    mul.wide.u32 %tmp, %i, 8;
    add.u64 %addr, %rem_base, %tmp;
    ld.global.u64 %r, [%addr];
    setp.lt.u64 %p_inrng, %r, %lo_val;
    @%p_inrng bra L_V4_HIST_NEXT;
    setp.gt.u64 %p_inrng, %r, %hi_val;
    @%p_inrng bra L_V4_HIST_NEXT;

    @!%p_lo0 bra L_V4_HIST_ATOM;
    setp.eq.u64 %p_r0, %r, 0;
    @!%p_r0 bra L_V4_HIST_ATOM;
    add.u32 %loc_z, %loc_z, 1;
    bra L_V4_HIST_NEXT;

L_V4_HIST_ATOM:
    sub.u64 %tmp, %r, %lo_val;
    shr.u64 %tmp, %tmp, %sh32;
    cvt.u32.u64 %b, %tmp;
    mul.wide.u32 %tmp, %b, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    atom.shared.add.u32 %dummy32, [%addr], %one32;
    mul.wide.u32 %tmp, %b, 8;
    mov.u64 %addr, s_bmin; add.u64 %addr, %addr, %tmp;
    atom.shared.min.u64 %dummy64, [%addr], %r;
    mov.u64 %addr, s_bmax; add.u64 %addr, %addr, %tmp;
    atom.shared.max.u64 %dummy64, [%addr], %r;
L_V4_HIST_NEXT:
    add.u32 %i, %i, 256;
    bra L_V4_HIST;

L_V4_HIST_FLUSH:
    setp.ne.u32 %p_r0, %loc_z, 0;
    @!%p_r0 bra L_V4_HIST_SYNC;
    atom.shared.add.u32 %dummy32, [s_hist], %loc_z;
    atom.shared.min.u64 %dummy64, [s_bmin], %zero64;
L_V4_HIST_SYNC:
    bar.sync 0;

    @!%p_t0 bra L_V4_RADIX_BCAST;
    mov.u64 %above, 0;
    mov.s32 %bi, 255;
L_V4_FIND_PIV:
    setp.lt.s32 %p_loop, %bi, 0;
    @%p_loop bra L_V4_PIV_STORE;
    mov.b32 %b, %bi;
    mul.wide.u32 %tmp, %b, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    ld.shared.u32 %cnt, [%addr];
    cvt.u64.u32 %tmp, %cnt;
    add.u64 %next_above, %above, %tmp;
    setp.ge.u64 %p_ge, %next_above, %rem_need;
    @!%p_ge bra L_V4_PIV_NEXT;
    sub.u64 %rem_need, %rem_need, %above;
    mul.wide.u32 %tmp, %b, 8;
    mov.u64 %addr, s_bmin; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %lo_val, [%addr];
    mov.u64 %addr, s_bmax; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %hi_val, [%addr];
    bra L_V4_PIV_STORE;
L_V4_PIV_NEXT:
    mov.u64 %above, %next_above;
    sub.s32 %bi, %bi, 1;
    bra L_V4_FIND_PIV;
L_V4_PIV_STORE:
    st.shared.u64 [s_sc+16], %lo_val;
    st.shared.u64 [s_sc+24], %hi_val;
    st.shared.u64 [s_sc+32], %rem_need;
L_V4_RADIX_BCAST:
    bar.sync 0;
    ld.shared.u64 %lo_val, [s_sc+16];
    ld.shared.u64 %hi_val, [s_sc+24];
    ld.shared.u64 %rem_need, [s_sc+32];
    bra L_V4_RADIX_LOOP;

L_V4_RADIX_DONE:
    mov.u64 %thresh, %lo_val;
    mov.u64 %tneed, %rem_need;

L_V4_PASS5:
    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %pin, %tmp;
    ld.global.nc.u32 %in_val, [%addr];
    cvt.u32.u64 %tneed32, %tneed;

    setp.ne.u32 %p_dec, %dmode, 0;
    @%p_dec bra L_V4_DECODE;

    // Pass 5A: Encode mode — compute (lo, freq) for target_tok = in_val
    mov.u64 %loc_sum, 0;
    mov.u32 %loc_ties, 0;
    mov.u32 %i, %r_tid;
L_V4_ENC:
    setp.ge.u32 %p_loop, %i, %in_val;
    @%p_loop bra L_V4_ENC_DONE;
    mul.wide.u32 %tmp, %i, 4;
    add.u64 %addr, %freq_base, %tmp;
    ld.global.u32 %tmp32, [%addr];
    setp.eq.u32 %p_f0, %tmp32, 0;
    @%p_f0 bra L_V4_ENC_NEXT;
    cvt.u64.u32 %tmp, %tmp32;
    add.u64 %loc_sum, %loc_sum, %tmp;
    mul.wide.u32 %tmp, %i, 8;
    add.u64 %addr, %rem_base, %tmp;
    ld.global.u64 %r, [%addr];
    setp.gt.u64 %p_gt, %r, %thresh;
    @%p_gt add.u64 %loc_sum, %loc_sum, 1;
    setp.eq.u64 %p_eq, %r, %thresh;
    @%p_eq add.u32 %loc_ties, %loc_ties, 1;
L_V4_ENC_NEXT:
    add.u32 %i, %i, 256;
    bra L_V4_ENC;
L_V4_ENC_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_sum;
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.u32 [%addr], %loc_ties;
    bar.sync 0;

    mov.u32 %stride, 128;
L_V4_ENC_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_V4_ENC_OUT;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_V4_ENC_SYNC;
    add.u32 %i, %r_tid, %stride;
    mul.wide.u32 %tmp, %i, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %oth_sum, [%addr];
    add.u64 %loc_sum, %loc_sum, %oth_sum;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_red; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %loc_sum;

    mul.wide.u32 %tmp, %i, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    ld.shared.u32 %oth_ties, [%addr];
    add.u32 %loc_ties, %loc_ties, %oth_ties;
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.u32 [%addr], %loc_ties;
L_V4_ENC_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_V4_ENC_RED;

L_V4_ENC_OUT:
    @!%p_t0 bra L_V4_EXIT;
    mov.u32 %ties_before, %loc_ties;
    min.u32 %t_add, %ties_before, %tneed32;
    cvt.u32.u64 %lo32, %loc_sum;
    add.u32 %lo32, %lo32, %t_add;

    mul.wide.u32 %tmp, %in_val, 4;
    add.u64 %addr, %freq_base, %tmp;
    ld.global.u32 %tf, [%addr];
    setp.eq.u32 %p_f0, %tf, 0;
    @%p_f0 bra L_V4_ENC_ST;
    mul.wide.u32 %tmp, %in_val, 8;
    add.u64 %addr, %rem_base, %tmp;
    ld.global.u64 %r, [%addr];
    setp.gt.u64 %p_gt, %r, %thresh;
    @%p_gt add.u32 %tf, %tf, 1;
    setp.eq.u64 %p_eq, %r, %thresh;
    setp.lt.u32 %p_act, %ties_before, %tneed32;
    and.pred %p_hit, %p_eq, %p_act;
    @%p_hit add.u32 %tf, %tf, 1;
L_V4_ENC_ST:
    st.global.u32 [%out_base], %in_val;
    st.global.u32 [%out_base+4], %lo32;
    st.global.u32 [%out_base+8], %tf;
    bra L_V4_EXIT;

    // Pass 5B: Decode mode — 2-level warp-scan chunked prefix sum with early exit
L_V4_DECODE:
    shr.u32 %warp, %r_tid, 5;
    and.b32 %wlane, %r_tid, 31;
    setp.eq.u32 %p_l31, %wlane, 31;
    mov.u32 %run_bgt, 0;
    mov.u32 %run_ties, 0;
    mov.u32 %base, 0;

L_V4_DEC_CHUNK:
    setp.ge.u32 %p_loop, %base, %n;
    @%p_loop bra L_V4_EXIT;
    add.u32 %idx, %base, %r_tid;
    mov.u32 %f_nt, 0;
    mov.u32 %is_eq, 0;
    setp.lt.u32 %p_act, %idx, %n;
    @!%p_act bra L_V4_DEC_WSCAN;
    mul.wide.u32 %tmp, %idx, 4;
    add.u64 %addr, %freq_base, %tmp;
    ld.global.u32 %tmp32, [%addr];
    setp.eq.u32 %p_f0, %tmp32, 0;
    @%p_f0 bra L_V4_DEC_WSCAN;
    mov.u32 %f_nt, %tmp32;
    mul.wide.u32 %tmp, %idx, 8;
    add.u64 %addr, %rem_base, %tmp;
    ld.global.u64 %r, [%addr];
    setp.gt.u64 %p_gt, %r, %thresh;
    @%p_gt add.u32 %f_nt, %f_nt, 1;
    setp.eq.u64 %p_eq, %r, %thresh;
    selp.u32 %is_eq, 1, 0, %p_eq;

L_V4_DEC_WSCAN:
    // Intra-warp inclusive scans of f_nt and is_eq
    mov.u32 %f_scan, %f_nt;
    mov.u32 %eq_scan, %is_eq;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %f_scan, 1, 0x0, 0xffffffff;  @%p_sh add.u32 %f_scan, %f_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %f_scan, 2, 0x0, 0xffffffff;  @%p_sh add.u32 %f_scan, %f_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %f_scan, 4, 0x0, 0xffffffff;  @%p_sh add.u32 %f_scan, %f_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %f_scan, 8, 0x0, 0xffffffff;  @%p_sh add.u32 %f_scan, %f_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %f_scan, 16, 0x0, 0xffffffff; @%p_sh add.u32 %f_scan, %f_scan, %sh_tmp;

    shfl.sync.up.b32 %sh_tmp|%p_sh, %eq_scan, 1, 0x0, 0xffffffff;  @%p_sh add.u32 %eq_scan, %eq_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %eq_scan, 2, 0x0, 0xffffffff;  @%p_sh add.u32 %eq_scan, %eq_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %eq_scan, 4, 0x0, 0xffffffff;  @%p_sh add.u32 %eq_scan, %eq_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %eq_scan, 8, 0x0, 0xffffffff;  @%p_sh add.u32 %eq_scan, %eq_scan, %sh_tmp;
    shfl.sync.up.b32 %sh_tmp|%p_sh, %eq_scan, 16, 0x0, 0xffffffff; @%p_sh add.u32 %eq_scan, %eq_scan, %sh_tmp;

    // Lane 31 of each of the 8 warps stores warp totals into s_hist[0..7] (f) and s_hist[16..23] (eq)
    @!%p_l31 bra L_V4_DEC_SYNC1;
    mul.wide.u32 %tmp, %warp, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    st.shared.u32 [%addr], %f_scan;
    st.shared.u32 [%addr+64], %eq_scan;
L_V4_DEC_SYNC1:
    bar.sync 0;

    // Thread 0 computes exclusive prefix sums across the 8 warps + chunk totals
    @!%p_t0 bra L_V4_DEC_SYNC2;
    mov.u32 %f_tot, 0;
    mov.u32 %eq_tot, 0;
    mov.u32 %i, 0;
L_V4_DEC_W0:
    setp.ge.u32 %p_loop, %i, 8;
    @%p_loop bra L_V4_DEC_W0_DONE;
    mul.wide.u32 %tmp, %i, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    ld.shared.u32 %tmp32, [%addr];
    st.shared.u32 [%addr+32], %f_tot;
    add.u32 %f_tot, %f_tot, %tmp32;
    ld.shared.u32 %tmp32, [%addr+64];
    st.shared.u32 [%addr+96], %eq_tot;
    add.u32 %eq_tot, %eq_tot, %tmp32;
    add.u32 %i, %i, 1;
    bra L_V4_DEC_W0;
L_V4_DEC_W0_DONE:
    st.shared.u32 [s_hist+128], %f_tot;
    st.shared.u32 [s_hist+132], %eq_tot;
L_V4_DEC_SYNC2:
    bar.sync 0;

    ld.shared.u32 %f_tot, [s_hist+128];
    ld.shared.u32 %eq_tot, [s_hist+132];
    add.u32 %tmp32, %run_ties, %eq_tot;
    min.u32 %tmp32, %tmp32, %tneed32;
    add.u32 %chunk_hi, %run_bgt, %f_tot;
    add.u32 %chunk_hi, %chunk_hi, %tmp32;

    setp.lt.u32 %p_found, %in_val, %chunk_hi;
    @%p_found bra L_V4_DEC_HIT;
    add.u32 %run_bgt, %run_bgt, %f_tot;
    add.u32 %run_ties, %run_ties, %eq_tot;
    add.u32 %base, %base, 256;
    bra L_V4_DEC_CHUNK;

L_V4_DEC_HIT:
    mul.wide.u32 %tmp, %warp, 4;
    mov.u64 %addr, s_hist; add.u64 %addr, %addr, %tmp;
    ld.shared.u32 %tmp32, [%addr+32];
    add.u32 %f_scan, %f_scan, %tmp32;
    ld.shared.u32 %tmp32, [%addr+96];
    add.u32 %eq_scan, %eq_scan, %tmp32;

    add.u32 %ties_excl, %run_ties, %eq_scan;
    sub.u32 %ties_excl, %ties_excl, %is_eq;
    setp.ne.u32 %p_eq, %is_eq, 0;
    setp.lt.u32 %p_act, %ties_excl, %tneed32;
    and.pred %p_hit, %p_eq, %p_act;
    selp.u32 %tie_inc, 1, 0, %p_hit;

    add.u32 %freq_idx, %f_nt, %tie_inc;
    sub.u32 %lo_idx, %f_scan, %f_nt;
    add.u32 %lo_idx, %lo_idx, %run_bgt;
    min.u32 %tmp32, %ties_excl, %tneed32;
    add.u32 %lo_idx, %lo_idx, %tmp32;
    add.u32 %hi_idx, %lo_idx, %freq_idx;

    setp.ne.u32 %p_hit, %freq_idx, 0;
    setp.ge.u32 %p_ge, %in_val, %lo_idx;
    setp.lt.u32 %p_act, %in_val, %hi_idx;
    and.pred %p_hit, %p_hit, %p_ge;
    and.pred %p_hit, %p_hit, %p_act;
    @%p_hit st.global.u32 [%out_base], %idx;
    @%p_hit st.global.u32 [%out_base+4], %lo_idx;
    @%p_hit st.global.u32 [%out_base+8], %freq_idx;

L_V4_EXIT:
    ret;
}

// 8. Fused Q/K RoPE + exact H_64/8 FWHT + QuaRot int16 K/V quantization & cache write.
// Grid: (heads + 2*kv_heads, total_slots, 1), Block: (64, 1, 1).
// Rotates Q in-place into d_qkv (for attention_gqa_quarot_i16_batched), and writes
// int16 rotated K/V + uint8 per-head shifts into the 2x-smaller VRAM KV cache.
.visible .entry rope_quarot_kv_write_batched(
    .param .u64 p_qkv,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_lanes,
    .param .u64 p_pos,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k_shifts,
    .param .u64 p_v_shifts,
    .param .u32 p_q_dim,
    .param .u32 p_kv_dim,
    .param .u32 p_qkv_dim,
    .param .u32 p_heads,
    .param .u32 p_kv_heads,
    .param .u32 p_max_ctx,
    .param .u32 p_neox
) {
    .shared .align 8 .s32 s_x[64];
    .shared .align 8 .s64 s_w[64];
    .shared .align 8 .u32 s_sh[1];

    .reg .pred %p_q, %p_k, %p_neox, %p_lt32, %p_inc, %p_even, %p_loop, %p_act, %p_t0, %p_z, %p_le;
    .reg .u32 %r_tid, %blk_h, %slot, %lane, %pos, %q_dim, %kv_dim, %qkv_dim, %heads, %kv_heads, %max_ctx, %neox;
    .reg .u32 %hk_end, %kh, %i0, %i1, %lo32, %hi32, %olo32, %ohi32, %bit, %part, %stride, %sh, %shm1, %hidx;
    .reg .s32 %val, %x0, %x1, %y0, %y1, %rot32;
    .reg .s16 %c16, %s16, %q16;
    .reg .u64 %pqkv, %pcos, %psin, %planes, %ppos, %pkc, %pvc, %pksh, %pvsh, %dst_kv, %dst_sh;
    .reg .u64 %tmp, %addr, %addr1, %slot_base, %el_addr, %rc_row, %rs_row, %mag, %omag, %max_abs, %q_mag, %f_u, %mask_u, %half_u, %rem_u, %odd_u, %inc_u, %pos_idx;
    .reg .b64 %x0_64, %x1_64, %c64, %s64, %t0, %t1, %r0, %r1, %v64, %p64, %s_add, %s_sub, %f, %rem, %odd, %inc, %cl, %a64, %mask_b, %half_b;

    ld.param.u64 %pqkv, [p_qkv];
    ld.param.u64 %pcos, [p_cos];
    ld.param.u64 %psin, [p_sin];
    ld.param.u64 %planes, [p_lanes];
    ld.param.u64 %ppos, [p_pos];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pksh, [p_k_shifts];
    ld.param.u64 %pvsh, [p_v_shifts];
    ld.param.u32 %q_dim, [p_q_dim];
    ld.param.u32 %kv_dim, [p_kv_dim];
    ld.param.u32 %qkv_dim, [p_qkv_dim];
    ld.param.u32 %heads, [p_heads];
    ld.param.u32 %kv_heads, [p_kv_heads];
    ld.param.u32 %max_ctx, [p_max_ctx];
    ld.param.u32 %neox, [p_neox];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %blk_h, %ctaid.x;
    mov.u32 %slot, %ctaid.y;
    setp.ne.u32 %p_neox, %neox, 0;
    setp.eq.u32 %p_t0, %r_tid, 0;

    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %planes, %tmp; ld.global.nc.u32 %lane, [%addr];
    add.u64 %addr, %ppos, %tmp;   ld.global.nc.u32 %pos, [%addr];

    mul.wide.u32 %tmp, %slot, %qkv_dim;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %slot_base, %pqkv, %tmp;

    setp.lt.u32 %p_q, %blk_h, %heads;
    add.u32 %hk_end, %heads, %kv_heads;
    setp.lt.u32 %p_k, %blk_h, %hk_end;

    @%p_q bra L_QR_LOAD_Q;
    @%p_k bra L_QR_LOAD_K;

    // V head (no RoPE)
    sub.u32 %kh, %blk_h, %hk_end;
    add.u32 %hidx, %q_dim, %kv_dim;
    mad.lo.u32 %hidx, %kh, 64, %hidx;
    add.u32 %hidx, %hidx, %r_tid;
    mul.wide.u32 %tmp, %hidx, 4;
    add.u64 %el_addr, %slot_base, %tmp;
    ld.global.s32 %val, [%el_addr];
    mov.u64 %dst_kv, %pvc;
    mov.u64 %dst_sh, %pvsh;
    bra L_QR_FWHT;

L_QR_LOAD_Q:
    mad.lo.u32 %hidx, %blk_h, 64, %r_tid;
    mul.wide.u32 %tmp, %hidx, 4;
    add.u64 %el_addr, %slot_base, %tmp;
    ld.global.s32 %val, [%el_addr];
    bra L_QR_ROPE;

L_QR_LOAD_K:
    sub.u32 %kh, %blk_h, %heads;
    mad.lo.u32 %hidx, %kh, 64, %q_dim;
    add.u32 %hidx, %hidx, %r_tid;
    mul.wide.u32 %tmp, %hidx, 4;
    add.u64 %el_addr, %slot_base, %tmp;
    ld.global.s32 %val, [%el_addr];
    mov.u64 %dst_kv, %pkc;
    mov.u64 %dst_sh, %pksh;

L_QR_ROPE:
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_x; add.u64 %addr, %addr, %tmp;
    st.shared.s32 [%addr], %val;
    bar.sync 0;

    setp.lt.u32 %p_lt32, %r_tid, 32;
    @!%p_lt32 bra L_QR_ROPE_SYNC;

    mul.wide.u32 %tmp, %pos, 32;
    shl.b64 %tmp, %tmp, 1;
    add.u64 %rc_row, %pcos, %tmp;
    add.u64 %rs_row, %psin, %tmp;
    mul.wide.u32 %tmp, %r_tid, 2;
    add.u64 %addr, %rc_row, %tmp; ld.global.nc.s16 %c16, [%addr]; cvt.s64.s16 %c64, %c16;
    add.u64 %addr, %rs_row, %tmp; ld.global.nc.s16 %s16, [%addr]; cvt.s64.s16 %s64, %s16;

    @%p_neox mov.u32 %i0, %r_tid;
    @%p_neox add.u32 %i1, %r_tid, 32;
    @!%p_neox shl.b32 %i0, %r_tid, 1;
    @!%p_neox add.u32 %i1, %i0, 1;

    mul.wide.u32 %tmp, %i0, 4; mov.u64 %addr, s_x; add.u64 %addr, %addr, %tmp; ld.shared.s32 %x0, [%addr];
    mul.wide.u32 %tmp, %i1, 4; mov.u64 %addr1, s_x; add.u64 %addr1, %addr1, %tmp; ld.shared.s32 %x1, [%addr1];
    cvt.s64.s32 %x0_64, %x0;
    cvt.s64.s32 %x1_64, %x1;

    mul.lo.s64 %t0, %x0_64, %c64;
    mul.lo.s64 %t1, %x1_64, %s64;
    sub.s64 %r0, %t0, %t1;
    shr.s64 %f, %r0, 14;
    and.b64 %rem, %r0, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y0, %cl;

    mul.lo.s64 %t0, %x0_64, %s64;
    mul.lo.s64 %t1, %x1_64, %c64;
    add.s64 %r1, %t0, %t1;
    shr.s64 %f, %r1, 14;
    and.b64 %rem, %r1, 0x3fff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x2000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647; max.s64 %cl, %cl, -2147483648; cvt.s32.s64 %y1, %cl;

    st.shared.s32 [%addr], %y0;
    st.shared.s32 [%addr1], %y1;
L_QR_ROPE_SYNC:
    bar.sync 0;
    mul.wide.u32 %tmp, %r_tid, 4;
    mov.u64 %addr, s_x; add.u64 %addr, %addr, %tmp;
    ld.shared.s32 %val, [%addr];

L_QR_FWHT:
    // Exact 6-stage H_64/8 FWHT: 5 warp butterflies + 1 shared exchange across warps
    cvt.s64.s32 %v64, %val;
    mov.b64 {%lo32, %hi32}, %v64;
    shfl.sync.bfly.b32 %olo32, %lo32, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi32, %hi32, 1, 0x1f, 0xffffffff;
    mov.b64 %p64, {%olo32, %ohi32};
    and.b32 %bit, %r_tid, 1; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo32, %hi32}, %v64;
    shfl.sync.bfly.b32 %olo32, %lo32, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi32, %hi32, 2, 0x1f, 0xffffffff;
    mov.b64 %p64, {%olo32, %ohi32};
    and.b32 %bit, %r_tid, 2; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo32, %hi32}, %v64;
    shfl.sync.bfly.b32 %olo32, %lo32, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi32, %hi32, 4, 0x1f, 0xffffffff;
    mov.b64 %p64, {%olo32, %ohi32};
    and.b32 %bit, %r_tid, 4; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo32, %hi32}, %v64;
    shfl.sync.bfly.b32 %olo32, %lo32, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi32, %hi32, 8, 0x1f, 0xffffffff;
    mov.b64 %p64, {%olo32, %ohi32};
    and.b32 %bit, %r_tid, 8; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo32, %hi32}, %v64;
    shfl.sync.bfly.b32 %olo32, %lo32, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %ohi32, %hi32, 16, 0x1f, 0xffffffff;
    mov.b64 %p64, {%olo32, %ohi32};
    and.b32 %bit, %r_tid, 16; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_w; add.u64 %addr, %addr, %tmp;
    st.shared.s64 [%addr], %v64;
    bar.sync 0;
    xor.b32 %part, %r_tid, 32;
    mul.wide.u32 %tmp, %part, 8;
    mov.u64 %addr, s_w; add.u64 %addr, %addr, %tmp;
    ld.shared.s64 %p64, [%addr];
    and.b32 %bit, %r_tid, 32; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %v64, %p64; sub.s64 %s_sub, %p64, %v64; selp.s64 %v64, %s_add, %s_sub, %p_even;

    shr.s64 %f, %v64, 3;
    and.b64 %rem, %v64, 7;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 4;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %rot32, %cl;

    @!%p_q bra L_QR_QUANT;
    st.global.s32 [%el_addr], %rot32;
    ret;

L_QR_QUANT:
    bar.sync 0;
    cvt.s64.s32 %v64, %rot32;
    abs.s64 %a64, %v64;
    mov.b64 %mag, %a64;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_w; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %mag;
    bar.sync 0;

    mov.u32 %stride, 32;
L_QR_MAX_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_QR_FIND_SH_INIT;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_QR_MAX_SYNC;
    add.u32 %part, %r_tid, %stride;
    mul.wide.u32 %tmp, %part, 8;
    mov.u64 %addr, s_w; add.u64 %addr, %addr, %tmp;
    ld.shared.u64 %omag, [%addr];
    max.u64 %mag, %mag, %omag;
    mul.wide.u32 %tmp, %r_tid, 8;
    mov.u64 %addr, s_w; add.u64 %addr, %addr, %tmp;
    st.shared.u64 [%addr], %mag;
L_QR_MAX_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_QR_MAX_RED;

L_QR_FIND_SH_INIT:
    @!%p_t0 bra L_QR_SH_BCAST;
    mov.u64 %max_abs, %mag;
    mov.u32 %sh, 0;
L_QR_FIND_SH:
    setp.ge.u32 %p_loop, %sh, 16;
    @%p_loop bra L_QR_SH_STORE;
    setp.eq.u32 %p_z, %sh, 0;
    @%p_z mov.u64 %q_mag, %max_abs;
    @%p_z bra L_QR_SH_CHK;
    shr.u64 %f_u, %max_abs, %sh;
    mov.u64 %mask_u, 1; shl.b64 %mask_u, %mask_u, %sh; sub.u64 %mask_u, %mask_u, 1;
    sub.u32 %shm1, %sh, 1;
    mov.u64 %half_u, 1; shl.b64 %half_u, %half_u, %shm1;
    and.b64 %rem_u, %max_abs, %mask_u;
    and.b64 %odd_u, %f_u, 1;
    add.u64 %rem_u, %rem_u, %odd_u;
    setp.gt.u64 %p_inc, %rem_u, %half_u;
    selp.u64 %inc_u, 1, 0, %p_inc;
    add.u64 %q_mag, %f_u, %inc_u;
L_QR_SH_CHK:
    setp.le.u64 %p_le, %q_mag, 32767;
    @%p_le bra L_QR_SH_STORE;
    add.u32 %sh, %sh, 1;
    bra L_QR_FIND_SH;
L_QR_SH_STORE:
    st.shared.u32 [s_sh], %sh;
L_QR_SH_BCAST:
    bar.sync 0;
    ld.shared.u32 %sh, [s_sh];

    setp.eq.u32 %p_z, %sh, 0;
    @%p_z mov.b64 %f, %v64;
    @%p_z bra L_QR_CLAMP;
    shr.s64 %f, %v64, %sh;
    mov.u64 %mask_u, 1; shl.b64 %mask_u, %mask_u, %sh; sub.u64 %mask_u, %mask_u, 1;
    sub.u32 %shm1, %sh, 1;
    mov.u64 %half_u, 1; shl.b64 %half_u, %half_u, %shm1;
    mov.b64 %mask_b, %mask_u;
    mov.b64 %half_b, %half_u;
    and.b64 %rem, %v64, %mask_b;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, %half_b;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
L_QR_CLAMP:
    min.s64 %cl, %f, 32767;
    max.s64 %cl, %cl, -32767;
    cvt.s16.s64 %q16, %cl;

    mad.lo.u32 %hidx, %lane, %kv_heads, %kh;
    mul.wide.u32 %pos_idx, %hidx, %max_ctx;
    cvt.u64.u32 %tmp, %pos;
    add.u64 %pos_idx, %pos_idx, %tmp;

    shl.b64 %tmp, %pos_idx, 6;
    cvt.u64.u32 %addr, %r_tid;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 1;
    add.u64 %addr, %dst_kv, %tmp;
    st.global.s16 [%addr], %q16;

    @%p_t0 add.u64 %addr, %dst_sh, %pos_idx;
    @%p_t0 st.global.u8 [%addr], %sh;
    ret;
}

// 9. Exact 128-bit integer GQA attention over QuaRot H_64/8 int16 KV cache (head_dim == 64).
// Grid: (heads, total_slots, 1), Block: (128, 1, 1).
// Dynamic shared memory: [0..511]=s_q, [512..1535]=s_r0, [1536..2559]=s_r1, [2560..]=s_sw[max_ctx].
.visible .entry attention_gqa_quarot_i16_batched(
    .param .u64 p_qkv,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k_shifts,
    .param .u64 p_v_shifts,
    .param .u64 p_lanes,
    .param .u64 p_pos,
    .param .u64 p_exp2_tbl,
    .param .u64 p_ctx,
    .param .u32 p_dim,
    .param .u32 p_qkv_dim,
    .param .u32 p_kv_heads,
    .param .u32 p_gqa_group,
    .param .u32 p_max_ctx,
    .param .s32 p_scale_log2e
) {
    .reg .pred %p_loop, %p_act, %p_l0, %p_t0, %p_inc, %p_tail, %p_w0, %p_hi, %p_neg, %p_hi0, %p_div, %p_ge, %p_even;
    .reg .u32 %r_tid, %head, %slot, %lane, %pos, %seq_len, %dim, %qkv_dim, %kv_heads, %gqa, %max_ctx, %kh;
    .reg .u32 %warp, %wlane, %t, %d, %t_lane, %stride, %cnt, %sh_off, %sh, %eff, %effm1, %bit, %part;
    .reg .u32 %lo0, %lo1, %olo0, %olo1, %w_u32, %tail_u32;
    .reg .s32 %qval, %k32, %v32, %sc, %max_s, %s0, %s1, %s2, %s3, %scale_log2e, %rot_o, %out_i32;
    .reg .s16 %k16, %v16;
    .reg .u64 %pqkv, %pkc, %pvc, %pksh, %pvsh, %planes, %ppos, %pexp, %pctx;
    .reg .u64 %sm_q, %sm_r0, %sm_r1, %sm_sw, %tmp, %addr, %q_base, %k_head_base, %v_head_base, %ksh_base, %vsh_base, %ctx_base;
    .reg .u64 %acc_lo, %o_lo, %w_sum, %local_ws, %r, %q_u64, %half_ws, %mask_u, %half_u;
    .reg .b64 %p64, %prod_hi, %acc_hi, %o_hi, %acc64, %o64, %s_add, %s_sub, %f, %rem, %odd, %inc, %cl, %mask_b, %half_b;
    .reg .b64 %delta, %fine, %idx64, %w0_64, %w1_64, %diff, %frac, %prod, %scale64, %res64;

    ld.param.u64 %pqkv, [p_qkv];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pksh, [p_k_shifts];
    ld.param.u64 %pvsh, [p_v_shifts];
    ld.param.u64 %planes, [p_lanes];
    ld.param.u64 %ppos, [p_pos];
    ld.param.u64 %pexp, [p_exp2_tbl];
    ld.param.u64 %pctx, [p_ctx];
    ld.param.u32 %dim, [p_dim];
    ld.param.u32 %qkv_dim, [p_qkv_dim];
    ld.param.u32 %kv_heads, [p_kv_heads];
    ld.param.u32 %gqa, [p_gqa_group];
    ld.param.u32 %max_ctx, [p_max_ctx];
    ld.param.s32 %scale_log2e, [p_scale_log2e];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %head, %ctaid.x;
    mov.u32 %slot, %ctaid.y;
    div.u32 %kh, %head, %gqa;

    mul.wide.u32 %tmp, %slot, 4;
    add.u64 %addr, %planes, %tmp; ld.global.nc.u32 %lane, [%addr];
    add.u64 %addr, %ppos, %tmp;   ld.global.nc.u32 %pos, [%addr];
    add.u32 %seq_len, %pos, 1;

    mov.u64 %sm_q, dyn_smem;
    add.u64 %sm_r0, %sm_q, 512;
    add.u64 %sm_r1, %sm_q, 1536;
    add.u64 %sm_sw, %sm_q, 2560;

    // Load pre-rotated Q_rot[slot, head, 0..63] into sm_q
    mul.wide.u32 %tmp, %slot, %qkv_dim;
    mad.wide.u32 %tmp, %head, 64, %tmp;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %q_base, %pqkv, %tmp;
    setp.lt.u32 %p_act, %r_tid, 64;
    @!%p_act bra L_QATTN_Q_SYNC;
    mul.wide.u32 %tmp, %r_tid, 4;
    add.u64 %addr, %q_base, %tmp;
    ld.global.s32 %qval, [%addr];
    add.u64 %addr, %sm_q, %tmp;
    st.shared.s32 [%addr], %qval;
L_QATTN_Q_SYNC:
    bar.sync 0;

    // Base pointers for (lane, kh) int16 K/V caches & uint8 shifts
    mad.lo.u32 %d, %lane, %kv_heads, %kh;
    mul.wide.u32 %tmp, %d, %max_ctx;
    add.u64 %ksh_base, %pksh, %tmp;
    add.u64 %vsh_base, %pvsh, %tmp;
    shl.b64 %tmp, %tmp, 7;  // * 64 * 2 bytes
    add.u64 %k_head_base, %pkc, %tmp;
    add.u64 %v_head_base, %pvc, %tmp;

    // Phase 1: Exact int64 Q_rot . K_rot_i16 -> round_shift_even(acc, 18 - k_sh)
    shr.u32 %warp, %r_tid, 5;
    and.b32 %wlane, %r_tid, 31;
    mov.s32 %max_s, -2147483648;
    mov.u32 %t, %warp;
L_QATTN_SCORE:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_QATTN_SCORE_DONE;
    cvt.u64.u32 %tmp, %t;
    shl.b64 %tmp, %tmp, 7;
    add.u64 %addr, %k_head_base, %tmp;

    // 2 dims per warp lane (d = wlane, wlane + 32)
    mul.wide.u32 %tmp, %wlane, 4;
    add.u64 %p64, %sm_q, %tmp; ld.shared.s32 %qval, [%p64];
    mul.wide.u32 %tmp, %wlane, 2;
    add.u64 %p64, %addr, %tmp; ld.global.nc.s16 %k16, [%p64];
    cvt.s32.s16 %k32, %k16;
    mul.wide.s32 %acc64, %qval, %k32;

    add.u32 %d, %wlane, 32;
    mul.wide.u32 %tmp, %d, 4;
    add.u64 %p64, %sm_q, %tmp; ld.shared.s32 %qval, [%p64];
    mul.wide.u32 %tmp, %d, 2;
    add.u64 %p64, %addr, %tmp; ld.global.nc.s16 %k16, [%p64];
    cvt.s32.s16 %k32, %k16;
    mul.wide.s32 %p64, %qval, %k32;
    add.s64 %acc64, %acc64, %p64;

    mov.u32 %sh_off, 16;
L_QATTN_WRED:
    setp.eq.u32 %p_act, %sh_off, 0;
    @%p_act bra L_QATTN_WRED_DONE;
    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, %sh_off, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, %sh_off, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    add.s64 %acc64, %acc64, %o64;
    shr.u32 %sh_off, %sh_off, 1;
    bra L_QATTN_WRED;
L_QATTN_WRED_DONE:
    setp.eq.u32 %p_l0, %wlane, 0;
    @!%p_l0 bra L_QATTN_SCORE_NEXT;
    cvt.u64.u32 %tmp, %t;
    add.u64 %addr, %ksh_base, %tmp;
    ld.global.nc.u8 %sh, [%addr];
    sub.u32 %eff, 18, %sh;
    sub.u32 %effm1, %eff, 1;
    shr.s64 %f, %acc64, %eff;
    mov.u64 %mask_u, 1; shl.b64 %mask_u, %mask_u, %eff; sub.u64 %mask_u, %mask_u, 1;
    mov.u64 %half_u, 1; shl.b64 %half_u, %half_u, %effm1;
    mov.b64 %mask_b, %mask_u;
    mov.b64 %half_b, %half_u;
    and.b64 %rem, %acc64, %mask_b;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, %half_b;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %sc, %cl;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    st.shared.s32 [%addr], %sc;
    max.s32 %max_s, %max_s, %sc;
L_QATTN_SCORE_NEXT:
    add.u32 %t, %t, 4;
    bra L_QATTN_SCORE;

L_QATTN_SCORE_DONE:
    setp.eq.u32 %p_l0, %wlane, 0;
    @!%p_l0 bra L_QATTN_MAX_SYNC;
    mul.wide.u32 %tmp, %warp, 4;
    add.u64 %addr, %sm_r0, %tmp;
    st.shared.s32 [%addr], %max_s;
L_QATTN_MAX_SYNC:
    bar.sync 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_QATTN_MAX_BCAST;
    ld.shared.s32 %s0, [%sm_r0];
    ld.shared.s32 %s1, [%sm_r0+4];
    ld.shared.s32 %s2, [%sm_r0+8];
    ld.shared.s32 %s3, [%sm_r0+12];
    max.s32 %s0, %s0, %s1;
    max.s32 %s2, %s2, %s3;
    max.s32 %s0, %s0, %s2;
    st.shared.s32 [%sm_r0], %s0;
L_QATTN_MAX_BCAST:
    bar.sync 0;
    ld.shared.s32 %max_s, [%sm_r0];
    bar.sync 0;

    // Phase 2: Exact exp2 Q0.30 weights & w_sum
    add.u64 %addr, %pexp, 16380;
    ld.global.nc.u32 %tail_u32, [%addr];
    max.u32 %tail_u32, %tail_u32, 1;
    cvt.s64.s32 %scale64, %scale_log2e;
    mov.u64 %local_ws, 0;
    mov.u32 %t, %r_tid;
L_QATTN_EXP:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_QATTN_EXP_DONE;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    ld.shared.s32 %sc, [%addr];
    cvt.s64.s32 %f, %max_s;
    cvt.s64.s32 %cl, %sc;
    sub.s64 %delta, %f, %cl;
    mul.lo.s64 %fine, %delta, %scale64;
    shr.s64 %idx64, %fine, 23;
    setp.ge.s64 %p_tail, %idx64, 4095;
    @!%p_tail bra L_QATTN_INTERP;
    mov.u32 %w_u32, %tail_u32;
    bra L_QATTN_W_STORE;
L_QATTN_INTERP:
    shl.b64 %p64, %idx64, 2;
    add.u64 %p64, %pexp, %p64;
    ld.global.nc.s32 %s0, [%p64];
    ld.global.nc.s32 %s1, [%p64+4];
    cvt.s64.s32 %w0_64, %s0;
    cvt.s64.s32 %w1_64, %s1;
    sub.s64 %diff, %w0_64, %w1_64;
    and.b64 %frac, %fine, 0x7fffff;
    mul.lo.s64 %prod, %diff, %frac;
    shr.s64 %f, %prod, 23;
    and.b64 %rem, %prod, 0x7fffff;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 0x400000;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    sub.s64 %f, %w0_64, %f;
    cvt.u32.u64 %w_u32, %f;
    setp.eq.u32 %p_w0, %w_u32, 0;
    @%p_w0 mov.u32 %w_u32, 1;
L_QATTN_W_STORE:
    st.shared.u32 [%addr], %w_u32;
    cvt.u64.u32 %tmp, %w_u32;
    add.u64 %local_ws, %local_ws, %tmp;
    add.u32 %t, %t, 128;
    bra L_QATTN_EXP;
L_QATTN_EXP_DONE:
    mul.wide.u32 %tmp, %r_tid, 8;
    add.u64 %addr, %sm_r0, %tmp;
    st.shared.u64 [%addr], %local_ws;
    bar.sync 0;

    mov.u32 %stride, 64;
L_QATTN_WS_RED:
    setp.eq.u32 %p_loop, %stride, 0;
    @%p_loop bra L_QATTN_WS_DONE;
    setp.lt.u32 %p_act, %r_tid, %stride;
    @!%p_act bra L_QATTN_WS_SYNC;
    add.u32 %d, %r_tid, %stride;
    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; ld.shared.u64 %o_lo, [%addr];
    add.u64 %local_ws, %local_ws, %o_lo;
    mul.wide.u32 %tmp, %r_tid, 8;
    add.u64 %addr, %sm_r0, %tmp; st.shared.u64 [%addr], %local_ws;
L_QATTN_WS_SYNC:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_QATTN_WS_RED;
L_QATTN_WS_DONE:
    ld.shared.u64 %w_sum, [%sm_r0];
    bar.sync 0;

    // Phase 3: Exact 128-bit weighted V_rot_i16 average + inverse H_64/8 FWHT
    and.b32 %d, %r_tid, 63;
    shr.u32 %t_lane, %r_tid, 6;
    setp.ge.u32 %p_hi, %r_tid, 64;

    mov.u64 %acc_lo, 0;
    mov.b64 %acc_hi, 0;
    mov.u32 %t, %t_lane;
L_QATTN_V:
    setp.ge.u32 %p_loop, %t, %seq_len;
    @%p_loop bra L_QATTN_V_DONE;
    mul.wide.u32 %tmp, %t, 4;
    add.u64 %addr, %sm_sw, %tmp;
    ld.shared.s32 %s0, [%addr];
    cvt.u64.u32 %tmp, %t;
    add.u64 %addr, %vsh_base, %tmp;
    ld.global.nc.u8 %sh, [%addr];
    shl.b64 %tmp, %tmp, 6;
    cvt.u64.u32 %addr, %d;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 1;
    add.u64 %addr, %v_head_base, %tmp;
    ld.global.nc.s16 %v16, [%addr];
    cvt.s32.s16 %v32, %v16;
    shl.b32 %v32, %v32, %sh;
    mul.wide.s32 %p64, %s0, %v32;
    shr.s64 %prod_hi, %p64, 63;
    add.cc.u64 %acc_lo, %acc_lo, %p64;
    addc.s64 %acc_hi, %acc_hi, %prod_hi;
    add.u32 %t, %t, 2;
    bra L_QATTN_V;
L_QATTN_V_DONE:
    @!%p_hi bra L_QATTN_V_SYNC;
    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; st.shared.u64 [%addr], %acc_lo;
    add.u64 %addr, %sm_r1, %tmp; st.shared.b64 [%addr], %acc_hi;
L_QATTN_V_SYNC:
    bar.sync 0;
    @%p_hi bra L_QATTN_FWHT_SYNC;

    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp; ld.shared.u64 %o_lo, [%addr];
    add.u64 %addr, %sm_r1, %tmp; ld.shared.b64 %o_hi, [%addr];
    add.cc.u64 %acc_lo, %acc_lo, %o_lo;
    addc.s64 %acc_hi, %acc_hi, %o_hi;

    shr.u64 %half_ws, %w_sum, 1;
    add.cc.u64 %acc_lo, %acc_lo, %half_ws;
    addc.s64 %acc_hi, %acc_hi, 0;

    setp.lt.s64 %p_neg, %acc_hi, 0;
    @!%p_neg bra L_QATTN_POS;
    not.b64 %acc_lo, %acc_lo;
    not.b64 %acc_hi, %acc_hi;
    add.cc.u64 %acc_lo, %acc_lo, 1;
    addc.u64 %acc_hi, %acc_hi, 0;
L_QATTN_POS:
    setp.eq.u64 %p_hi0, %acc_hi, 0;
    @!%p_hi0 bra L_QATTN_DIV128;
    div.u64 %q_u64, %acc_lo, %w_sum;
    bra L_QATTN_SIGN;
L_QATTN_DIV128:
    mov.u64 %r, %acc_hi;
    mov.u64 %q_u64, 0;
    mov.u32 %cnt, 64;
L_QATTN_DIV_LOOP:
    setp.eq.u32 %p_div, %cnt, 0;
    @%p_div bra L_QATTN_SIGN;
    shr.u64 %tmp, %acc_lo, 63;
    shl.b64 %r, %r, 1;
    or.b64 %r, %r, %tmp;
    shl.b64 %acc_lo, %acc_lo, 1;
    shl.b64 %q_u64, %q_u64, 1;
    setp.ge.u64 %p_ge, %r, %w_sum;
    @%p_ge sub.u64 %r, %r, %w_sum;
    @%p_ge or.b64 %q_u64, %q_u64, 1;
    sub.u32 %cnt, %cnt, 1;
    bra L_QATTN_DIV_LOOP;
L_QATTN_SIGN:
    mov.b64 %res64, %q_u64;
    @%p_neg neg.s64 %res64, %res64;
    min.s64 %cl, %res64, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %rot_o, %cl;

    // Inverse H_64/8 FWHT on threads 0..63 (warps 0 and 1 are fully active)
    cvt.s64.s32 %acc64, %rot_o;
    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, 1, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    and.b32 %bit, %d, 1; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, 2, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    and.b32 %bit, %d, 2; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, 4, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    and.b32 %bit, %d, 4; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, 8, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    and.b32 %bit, %d, 8; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    mov.b64 {%lo0, %lo1}, %acc64;
    shfl.sync.bfly.b32 %olo0, %lo0, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %olo1, %lo1, 16, 0x1f, 0xffffffff;
    mov.b64 %o64, {%olo0, %olo1};
    and.b32 %bit, %d, 16; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    mul.wide.u32 %tmp, %d, 8;
    add.u64 %addr, %sm_r0, %tmp;
    st.shared.s64 [%addr], %acc64;

L_QATTN_FWHT_SYNC:
    bar.sync 0;
    @%p_hi bra L_QATTN_EXIT;

    xor.b32 %part, %d, 32;
    mul.wide.u32 %tmp, %part, 8;
    add.u64 %addr, %sm_r0, %tmp;
    ld.shared.s64 %o64, [%addr];
    and.b32 %bit, %d, 32; setp.eq.u32 %p_even, %bit, 0;
    add.s64 %s_add, %acc64, %o64; sub.s64 %s_sub, %o64, %acc64; selp.s64 %acc64, %s_add, %s_sub, %p_even;

    shr.s64 %f, %acc64, 3;
    and.b64 %rem, %acc64, 7;
    and.b64 %odd, %f, 1;
    add.s64 %rem, %rem, %odd;
    setp.gt.s64 %p_inc, %rem, 4;
    selp.s64 %inc, 1, 0, %p_inc;
    add.s64 %f, %f, %inc;
    min.s64 %cl, %f, 2147483647;
    max.s64 %cl, %cl, -2147483648;
    cvt.s32.s64 %out_i32, %cl;

    mul.wide.u32 %tmp, %slot, %dim;
    mad.wide.u32 %tmp, %head, 64, %tmp;
    cvt.u64.u32 %addr, %d;
    add.u64 %tmp, %tmp, %addr;
    shl.b64 %tmp, %tmp, 2;
    add.u64 %ctx_base, %pctx, %tmp;
    st.global.s32 [%ctx_base], %out_i32;
L_QATTN_EXIT:
    ret;
}
)";
}

std::string build_hdet1_dp4a_ptx() {
    std::string ptx;
    ptx.reserve(98304);
    ptx += ".version 7.0\n"
           ".target sm_75\n"
           ".address_size 64\n"
           "\n"
           ".visible .entry pack_x_planes(\n"
           "    .param .u64 p_x,\n"
           "    .param .u64 p_xp,\n"
           "    .param .u64 p_mode,\n"
           "    .param .u32 p_total_quads\n"
           ") {\n"
           "    .reg .pred %p_in, %p_lead, %p_m16, %p_m24;\n"
           "    .reg .u32 %r_tid, %r_bid, %r_ntid, %idx, %n, %lane8, %blk_idx;\n"
           "    .reg .u32 %x0, %x1, %x2, %x3, %lo01, %lo23, %hi01, %hi23;\n"
           "    .reg .u32 %u0, %u1, %u2, %s3;\n"
           "    .reg .u32 %m16, %m24, %t0, %t1, %t2, %t3, %sh, %mode;\n"
           "    .reg .u64 %px, %pxp, %pmode, %off, %in_addr, %out_addr, %m_addr, %blk64;\n"
           "    ld.param.u64 %px, [p_x];\n"
           "    ld.param.u64 %pxp, [p_xp];\n"
           "    ld.param.u64 %pmode, [p_mode];\n"
           "    ld.param.u32 %n, [p_total_quads];\n"
           "    mov.u32 %r_tid, %tid.x;\n"
           "    mov.u32 %r_bid, %ctaid.x;\n"
           "    mov.u32 %r_ntid, %ntid.x;\n"
           "    mad.lo.u32 %idx, %r_bid, %r_ntid, %r_tid;\n"
           "    setp.lt.u32 %p_in, %idx, %n;\n"
           "    mov.u32 %m16, 0;\n"
           "    mov.u32 %m24, 0;\n"
           "    @!%p_in bra L_REDUCE;\n"
           "    mul.wide.u32 %off, %idx, 16;\n"
           "    add.u64 %in_addr, %px, %off;\n"
           "    add.u64 %out_addr, %pxp, %off;\n"
           "    ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%in_addr];\n"
           "    add.u32 %t0, %x0, 32768;\n"
           "    add.u32 %t1, %x1, 32768;\n"
           "    add.u32 %t2, %x2, 32768;\n"
           "    add.u32 %t3, %x3, 32768;\n"
           "    or.b32 %m16, %t0, %t1;\n"
           "    or.b32 %t2, %t2, %t3;\n"
           "    or.b32 %m16, %m16, %t2;\n"
           "    and.b32 %m16, %m16, 0xffff0000;\n"
           "    add.u32 %t0, %x0, 8388608;\n"
           "    add.u32 %t1, %x1, 8388608;\n"
           "    add.u32 %t2, %x2, 8388608;\n"
           "    add.u32 %t3, %x3, 8388608;\n"
           "    or.b32 %m24, %t0, %t1;\n"
           "    or.b32 %t2, %t2, %t3;\n"
           "    or.b32 %m24, %m24, %t2;\n"
           "    and.b32 %m24, %m24, 0xff000000;\n"
           "    prmt.b32 %lo01, %x0, %x1, 0x5410;\n"
           "    prmt.b32 %lo23, %x2, %x3, 0x5410;\n"
           "    prmt.b32 %u0, %lo01, %lo23, 0x6420;\n"
           "    prmt.b32 %u1, %lo01, %lo23, 0x7531;\n"
           "    prmt.b32 %hi01, %x0, %x1, 0x7632;\n"
           "    prmt.b32 %hi23, %x2, %x3, 0x7632;\n"
           "    prmt.b32 %u2, %hi01, %hi23, 0x6420;\n"
           "    prmt.b32 %s3, %hi01, %hi23, 0x7531;\n"
           "    st.global.v4.u32 [%out_addr], {%u0, %u1, %u2, %s3};\n"
           "L_REDUCE:\n"
           "    shfl.sync.bfly.b32 %sh, %m16, 4, 0x1f, 0xffffffff; or.b32 %m16, %m16, %sh;\n"
           "    shfl.sync.bfly.b32 %sh, %m16, 2, 0x1f, 0xffffffff; or.b32 %m16, %m16, %sh;\n"
           "    shfl.sync.bfly.b32 %sh, %m16, 1, 0x1f, 0xffffffff; or.b32 %m16, %m16, %sh;\n"
           "    shfl.sync.bfly.b32 %sh, %m24, 4, 0x1f, 0xffffffff; or.b32 %m24, %m24, %sh;\n"
           "    shfl.sync.bfly.b32 %sh, %m24, 2, 0x1f, 0xffffffff; or.b32 %m24, %m24, %sh;\n"
           "    shfl.sync.bfly.b32 %sh, %m24, 1, 0x1f, 0xffffffff; or.b32 %m24, %m24, %sh;\n"
           "    @!%p_in bra L_PACK_EXIT;\n"
           "    and.b32 %lane8, %idx, 7;\n"
           "    setp.eq.u32 %p_lead, %lane8, 0;\n"
           "    @!%p_lead bra L_PACK_EXIT;\n"
           "    setp.eq.u32 %p_m16, %m16, 0;\n"
           "    setp.eq.u32 %p_m24, %m24, 0;\n"
           "    selp.u32 %mode, 1, 0, %p_m24;\n"
           "    selp.u32 %mode, 2, %mode, %p_m16;\n"
           "    shr.u32 %blk_idx, %idx, 3;\n"
           "    cvt.u64.u32 %blk64, %blk_idx;\n"
           "    add.u64 %m_addr, %pmode, %blk64;\n"
           "    st.global.u8 [%m_addr], %mode;\n"
           "L_PACK_EXIT:\n"
           "    ret;\n"
           "}\n";
    append_matvec_kernel_ptx(ptx, 1, 1, false);
    append_matvec_kernel_ptx(ptx, 4, 1, false);
    append_matvec_kernel_ptx(ptx, 8, 1, false);
    append_matvec_kernel_ptx(ptx, 1, 4, false);
    append_matvec_kernel_ptx(ptx, 4, 4, false);
    append_matvec_kernel_ptx(ptx, 1, 1, true);
    append_matvec_kernel_ptx(ptx, 4, 1, true);
    append_matvec_kernel_ptx(ptx, 8, 1, true);
    append_matvec_kernel_ptx(ptx, 1, 4, true);
    append_matvec_kernel_ptx(ptx, 4, 4, true);
    append_resident_layer_kernels_ptx(ptx);
    return ptx;
}

std::uint64_t mix64(std::uint64_t a, std::uint64_t b) {
    a ^= b + 0x9e3779b97f4a7c15ULL + (a << 6u) + (a >> 2u);
    return a;
}

std::uint64_t hash_block(std::uint64_t h, const Q8_0_Block& blk) {
    h = mix64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(blk.scale_q8_24)));
    for (int i = 0; i < 4; ++i) {
        std::uint64_t w = 0;
        std::memcpy(&w, blk.qs.data() + i * 8, 8);
        h = mix64(h, w);
    }
    return h;
}

std::uint64_t weight_fingerprint(const Q8_0_Block* weights, std::size_t rows, std::size_t blocks) {
    const std::size_t total = rows * blocks;
    std::uint64_t h = (static_cast<std::uint64_t>(rows) << 32u) ^ static_cast<std::uint64_t>(blocks);
    if (total == 0) return h;
    if (total <= 256u) {
        for (std::size_t i = 0; i < total; ++i) h = hash_block(h, weights[i]);
        return h;
    }
    h = hash_block(h, weights[0]);
    h = hash_block(h, weights[total / 3u]);
    h = hash_block(h, weights[(total * 2u) / 3u]);
    h = hash_block(h, weights[total - 1u]);
    return h;
}

std::uint64_t i16_fingerprint(const std::int16_t* data, std::size_t n) {
    std::uint64_t h = static_cast<std::uint64_t>(n);
    if (n == 0) return h;
    const std::size_t step = n <= 64u ? 1u : (n / 32u);
    for (std::size_t i = 0; i < n; i += step) {
        h = mix64(h, static_cast<std::uint64_t>(static_cast<std::uint16_t>(data[i])));
    }
    h = mix64(h, static_cast<std::uint64_t>(static_cast<std::uint16_t>(data[n - 1u])));
    return h;
}

std::uint64_t i32_fingerprint(const std::int32_t* data, std::size_t n) {
    std::uint64_t h = static_cast<std::uint64_t>(n);
    if (n == 0) return h;
    const std::size_t step = n <= 64u ? 1u : (n / 32u);
    for (std::size_t i = 0; i < n; i += step) {
        h = mix64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(data[i])));
    }
    h = mix64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(data[n - 1u])));
    return h;
}

struct CachedWeights {
    CUdeviceptr d_qs = 0;
    CUdeviceptr d_sc = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::uint64_t fingerprint = 0;
    bool is_q4 = false;
};

struct CachedI16 {
    CUdeviceptr d_ptr = 0;
    std::size_t count = 0;
    std::uint64_t fingerprint = 0;
};

struct CachedCanonMask {
    std::uint32_t vocab_size = 0;
    std::uint32_t static_banned_count = 0;
    std::uint32_t multi_space_banned_count = 0;
    std::uint64_t fingerprint = 0;
    CUdeviceptr d_static_ban = 0;
    CUdeviceptr d_multi_space_ban = 0;
    CUdeviceptr d_u_multi_space_end = 0;
    CUdeviceptr d_u_accept_v_mask = 0;
    CUdeviceptr d_rsp_begin = 0;
    CUdeviceptr d_rsp_nodes = 0;
    CUdeviceptr d_lc_begin = 0;
    CUdeviceptr d_lc_entries = 0;
};

struct CudaKvCache {
    std::size_t num_layers = 0;
    std::size_t batch_cap = 0;
    std::size_t kv_heads = 0;
    std::size_t max_ctx = 0;
    std::size_t head_dim = 0;
    bool quarot_i16 = false;
    std::vector<CUdeviceptr> d_k;
    std::vector<CUdeviceptr> d_v;
    std::vector<CUdeviceptr> d_k_sh;
    std::vector<CUdeviceptr> d_v_sh;
};

struct CudaRuntime {
    std::mutex mu;
    bool probed = false;
    bool ok = false;
    std::string dev_name;
    std::string last_error;

    void* lib = nullptr;
    FnCuInit cuInit = nullptr;
    FnCuDeviceGetCount cuDeviceGetCount = nullptr;
    FnCuDeviceGet cuDeviceGet = nullptr;
    FnCuDeviceGetName cuDeviceGetName = nullptr;
    FnCuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    FnCuCtxCreateV2 cuCtxCreate_v2 = nullptr;
    FnCuCtxSetCurrent cuCtxSetCurrent = nullptr;
    FnCuStreamCreate cuStreamCreate = nullptr;
    FnCuStreamSynchronize cuStreamSynchronize = nullptr;
    FnCuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    FnCuModuleGetFunction cuModuleGetFunction = nullptr;
    FnCuMemAllocV2 cuMemAlloc_v2 = nullptr;
    FnCuMemFreeV2 cuMemFree_v2 = nullptr;
    FnCuMemGetInfoV2 cuMemGetInfo_v2 = nullptr;
    FnCuMemHostAlloc cuMemHostAlloc = nullptr;
    FnCuMemFreeHost cuMemFreeHost = nullptr;
    FnCuMemcpyHtoDV2 cuMemcpyHtoD_v2 = nullptr;
    FnCuMemcpyHtoDAsyncV2 cuMemcpyHtoDAsync_v2 = nullptr;
    FnCuMemcpyDtoHAsyncV2 cuMemcpyDtoHAsync_v2 = nullptr;
    FnCuLaunchKernel cuLaunchKernel = nullptr;

    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn_pack = nullptr;
    CUfunction fn_t1 = nullptr;
    CUfunction fn_t4 = nullptr;
    CUfunction fn_t8 = nullptr;
    CUfunction fn_t1_sk4 = nullptr;
    CUfunction fn_t4_sk4 = nullptr;
    CUfunction fn_q4_t1 = nullptr;
    CUfunction fn_q4_t4 = nullptr;
    CUfunction fn_q4_t8 = nullptr;
    CUfunction fn_q4_t1_sk4 = nullptr;
    CUfunction fn_q4_t4_sk4 = nullptr;
    CUfunction fn_rmsnorm = nullptr;
    CUfunction fn_rope_kv = nullptr;
    CUfunction fn_attn = nullptr;
    CUfunction fn_add_sat = nullptr;
    CUfunction fn_silu_mul = nullptr;
    CUfunction fn_v4_fill_banned = nullptr;
    CUfunction fn_v4_code = nullptr;
    CUfunction fn_rope_quarot_kv = nullptr;
    CUfunction fn_attn_quarot = nullptr;

    CUdeviceptr d_exp2_tbl = 0;
    CUdeviceptr d_silu_tbl = 0;
    std::int32_t silu_min_out = 0;

    std::unordered_map<const Q8_0_Block*, CachedWeights> weights_cache;
    std::unordered_map<const std::int16_t*, CachedI16> i16_cache;
    std::unordered_map<const std::int32_t*, CachedI16> i32_cache;
    std::unordered_map<const void*, CachedCanonMask> canon_cache;
    std::size_t cached_weight_bytes = 0;

    std::int32_t* h_x = nullptr;
    std::size_t h_x_cap = 0;
    std::int32_t* h_y = nullptr;
    std::size_t h_y_cap = 0;
    std::int32_t* h_lin = nullptr;
    std::size_t h_lin_cap = 0;
    std::int32_t* h_tap = nullptr;
    std::size_t h_tap_cap = 0;
    std::uint32_t* h_meta = nullptr;
    std::size_t h_meta_cap = 0;
    std::int32_t* h_v4_prev = nullptr;
    std::size_t h_v4_prev_cap = 0;
    std::uint32_t* h_v4_in = nullptr;
    std::size_t h_v4_in_cap = 0;
    std::uint32_t* h_v4_out = nullptr;
    std::size_t h_v4_out_cap = 0;

    CUdeviceptr d_x = 0;
    std::size_t d_x_cap = 0;
    CUdeviceptr d_xp = 0;
    std::size_t d_xp_cap = 0;
    CUdeviceptr d_mode = 0;
    std::size_t d_mode_cap = 0;
    CUdeviceptr d_y = 0;
    std::size_t d_y_cap = 0;

    // Resident activation scratch buffers (grown on demand)
    CUdeviceptr d_hidden = 0;
    std::size_t d_hidden_cap = 0;
    CUdeviceptr d_norm = 0;
    std::size_t d_norm_cap = 0;
    CUdeviceptr d_qkv = 0;
    std::size_t d_qkv_cap = 0;
    CUdeviceptr d_ctx = 0;
    std::size_t d_ctx_cap = 0;
    CUdeviceptr d_proj = 0;
    std::size_t d_proj_cap = 0;
    CUdeviceptr d_gu = 0;
    std::size_t d_gu_cap = 0;
    CUdeviceptr d_ffn_act = 0;
    std::size_t d_ffn_act_cap = 0;
    CUdeviceptr d_logits_in = 0;
    std::size_t d_logits_in_cap = 0;
    CUdeviceptr d_lanes = 0;
    CUdeviceptr d_pos = 0;
    std::size_t d_meta_cap = 0;

    // GPU-resident v4 softmax & coding scratch buffers
    CUdeviceptr d_v4_banned = 0;
    std::size_t d_v4_banned_cap = 0;
    CUdeviceptr d_v4_valid_n = 0;
    std::size_t d_v4_valid_n_cap = 0;
    CUdeviceptr d_v4_freq = 0;
    std::size_t d_v4_freq_cap = 0;
    CUdeviceptr d_v4_rem = 0;
    std::size_t d_v4_rem_cap = 0;
    CUdeviceptr d_v4_prev = 0;
    std::size_t d_v4_prev_cap = 0;
    CUdeviceptr d_v4_in = 0;
    std::size_t d_v4_in_cap = 0;
    CUdeviceptr d_v4_out = 0;
    std::size_t d_v4_out_cap = 0;

    std::vector<std::uint32_t> host_qs_tmp;
    std::vector<std::int32_t> host_sc_tmp;

    bool init_locked() {
        if (probed) return ok;
        probed = true;
        lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) return false;
        if (!load_sym(lib, "cuInit", cuInit) ||
            !load_sym(lib, "cuDeviceGetCount", cuDeviceGetCount) ||
            !load_sym(lib, "cuDeviceGet", cuDeviceGet) ||
            !load_sym(lib, "cuDeviceGetName", cuDeviceGetName) ||
            !load_sym(lib, "cuDeviceGetAttribute", cuDeviceGetAttribute) ||
            !load_sym(lib, "cuCtxCreate_v2", cuCtxCreate_v2) ||
            !load_sym(lib, "cuCtxSetCurrent", cuCtxSetCurrent) ||
            !load_sym(lib, "cuStreamCreate", cuStreamCreate) ||
            !load_sym(lib, "cuStreamSynchronize", cuStreamSynchronize) ||
            !load_sym(lib, "cuModuleLoadDataEx", cuModuleLoadDataEx) ||
            !load_sym(lib, "cuModuleGetFunction", cuModuleGetFunction) ||
            !load_sym(lib, "cuMemAlloc_v2", cuMemAlloc_v2) ||
            !load_sym(lib, "cuMemFree_v2", cuMemFree_v2) ||
            !load_sym(lib, "cuMemHostAlloc", cuMemHostAlloc) ||
            !load_sym(lib, "cuMemFreeHost", cuMemFreeHost) ||
            !load_sym(lib, "cuMemcpyHtoD_v2", cuMemcpyHtoD_v2) ||
            !load_sym(lib, "cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2) ||
            !load_sym(lib, "cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2) ||
            !load_sym(lib, "cuLaunchKernel", cuLaunchKernel)) {
            return false;
        }
        (void)load_sym(lib, "cuMemGetInfo_v2", cuMemGetInfo_v2);
        if (cuInit(0) != kCudaSuccess) return false;
        int count = 0;
        if (cuDeviceGetCount(&count) != kCudaSuccess || count <= 0) return false;

        int chosen = -1;
        for (int i = 0; i < count; ++i) {
            CUdevice d = 0;
            if (cuDeviceGet(&d, i) != kCudaSuccess) continue;
            int maj = 0, min = 0;
            if (cuDeviceGetAttribute(&maj, kCuDevAttrMajor, d) != kCudaSuccess ||
                cuDeviceGetAttribute(&min, kCuDevAttrMinor, d) != kCudaSuccess) {
                continue;
            }
            if (maj > 7 || (maj == 7 && min >= 5)) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) return false;

        CUdevice dev = 0;
        if (cuDeviceGet(&dev, chosen) != kCudaSuccess) return false;
        char name_buf[256]{};
        if (cuDeviceGetName(name_buf, static_cast<int>(sizeof(name_buf) - 1u), dev) == kCudaSuccess) {
            dev_name = name_buf;
        }
        if (cuCtxCreate_v2(&ctx, 0u, dev) != kCudaSuccess) return false;
        if (cuStreamCreate(&stream, kCuStreamNonBlocking) != kCudaSuccess) return false;

        const std::string ptx = build_hdet1_dp4a_ptx();
        char err_log[8192]{};
        std::size_t err_log_sz = sizeof(err_log);
        int opts[2] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
        void* opt_vals[2] = {err_log, reinterpret_cast<void*>(err_log_sz)};
        const CUresult mod_rc = cuModuleLoadDataEx(&mod, ptx.c_str(), 2u, opts, opt_vals);
        if (mod_rc != kCudaSuccess) {
            last_error = "cuModuleLoadDataEx rc=" + std::to_string(mod_rc) + ": " + std::string(err_log);
            return false;
        }
        if (cuModuleGetFunction(&fn_pack, mod, "pack_x_planes") != kCudaSuccess ||
            cuModuleGetFunction(&fn_t1, mod, "matvec_q8_dp4a_t1") != kCudaSuccess ||
            cuModuleGetFunction(&fn_t4, mod, "matvec_q8_dp4a_t4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_t8, mod, "matvec_q8_dp4a_t8") != kCudaSuccess ||
            cuModuleGetFunction(&fn_t1_sk4, mod, "matvec_q8_dp4a_t1_sk4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_t4_sk4, mod, "matvec_q8_dp4a_t4_sk4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_q4_t1, mod, "matvec_q4_dp4a_t1") != kCudaSuccess ||
            cuModuleGetFunction(&fn_q4_t4, mod, "matvec_q4_dp4a_t4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_q4_t8, mod, "matvec_q4_dp4a_t8") != kCudaSuccess ||
            cuModuleGetFunction(&fn_q4_t1_sk4, mod, "matvec_q4_dp4a_t1_sk4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_q4_t4_sk4, mod, "matvec_q4_dp4a_t4_sk4") != kCudaSuccess ||
            cuModuleGetFunction(&fn_rmsnorm, mod, "rmsnorm_q16_15_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_rope_kv, mod, "rope_and_kv_write_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_attn, mod, "attention_gqa_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_add_sat, mod, "add_sat_q16_15_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_silu_mul, mod, "silu_mul_q16_15_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_v4_fill_banned, mod, "v4_fill_banned_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_v4_code, mod, "v4_logits_to_interval_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_rope_quarot_kv, mod, "rope_quarot_kv_write_batched") != kCudaSuccess ||
            cuModuleGetFunction(&fn_attn_quarot, mod, "attention_gqa_quarot_i16_batched") != kCudaSuccess) {
            last_error = "cuModuleGetFunction failed";
            return false;
        }

        // Upload static lookup tables once
        if (cuMemAlloc_v2(&d_exp2_tbl, tables::kExp2Q0_30.size() * sizeof(std::int32_t)) != kCudaSuccess ||
            cuMemAlloc_v2(&d_silu_tbl, tables::kSiluQ4_27.size() * sizeof(std::int32_t)) != kCudaSuccess ||
            cuMemcpyHtoD_v2(d_exp2_tbl, tables::kExp2Q0_30.data(), tables::kExp2Q0_30.size() * sizeof(std::int32_t)) != kCudaSuccess ||
            cuMemcpyHtoD_v2(d_silu_tbl, tables::kSiluQ4_27.data(), tables::kSiluQ4_27.size() * sizeof(std::int32_t)) != kCudaSuccess) {
            last_error = "failed to upload static LUTs";
            return false;
        }
        silu_min_out = static_cast<std::int32_t>(round_shift_even(tables::kSiluQ4_27.front(), 12));

        ok = true;
        g_cuda_runtime_active.store(true, std::memory_order_release);
        return true;
    }

    template <typename T>
    bool ensure_host_pinned_locked(T*& ptr, std::size_t& cap, std::size_t need) {
        if (need <= cap) return true;
        const std::size_t new_cap = std::max<std::size_t>(need, cap * 2u);
        if (ptr != nullptr) {
            cuMemFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
        void* p = nullptr;
        if (cuMemHostAlloc(&p, new_cap * sizeof(T), kCuMemHostAllocPortable) != kCudaSuccess) return false;
        ptr = static_cast<T*>(p);
        cap = new_cap;
        return true;
    }

    bool ensure_dev_bytes_locked(CUdeviceptr& ptr, std::size_t& cap, std::size_t need_bytes) {
        if (need_bytes <= cap) return true;
        const std::size_t new_cap = std::max<std::size_t>(need_bytes, cap * 2u);
        if (ptr != 0) {
            cuMemFree_v2(ptr);
            ptr = 0;
            cap = 0;
        }
        if (cuMemAlloc_v2(&ptr, new_cap) != kCudaSuccess) return false;
        cap = new_cap;
        return true;
    }

    bool ensure_staging_locked(std::size_t x_elems, std::size_t mode_elems, std::size_t y_elems) {
        return ensure_host_pinned_locked(h_x, h_x_cap, x_elems) &&
               ensure_host_pinned_locked(h_y, h_y_cap, y_elems) &&
               ensure_dev_bytes_locked(d_x, d_x_cap, x_elems * sizeof(std::int32_t)) &&
               ensure_dev_bytes_locked(d_xp, d_xp_cap, x_elems * sizeof(std::uint32_t)) &&
               ensure_dev_bytes_locked(d_mode, d_mode_cap, mode_elems) &&
               ensure_dev_bytes_locked(d_y, d_y_cap, y_elems * sizeof(std::int32_t));
    }

    const CachedWeights* get_or_upload_weights_locked(const Q8_0_Block* weights, std::size_t rows, std::size_t cols) {
        const std::size_t blocks = cols / 32u;
        const std::uint64_t fp = weight_fingerprint(weights, rows, blocks);
        auto it = weights_cache.find(weights);
        if (it != weights_cache.end()) {
            if (it->second.rows == rows && it->second.cols == cols && it->second.fingerprint == fp) {
                return &it->second;
            }
            const std::size_t old_blocks = it->second.cols / 32u;
            const std::size_t old_words_per_blk = it->second.is_q4 ? 4u : 8u;
            const std::size_t old_bytes =
                old_blocks * old_words_per_blk * it->second.rows * sizeof(std::uint32_t) +
                old_blocks * it->second.rows * sizeof(std::int32_t);
            cached_weight_bytes = (cached_weight_bytes >= old_bytes) ? (cached_weight_bytes - old_bytes) : 0u;
            if (it->second.d_qs != 0) cuMemFree_v2(it->second.d_qs);
            if (it->second.d_sc != 0) cuMemFree_v2(it->second.d_sc);
            weights_cache.erase(it);
        }

        bool all_q4 = true;
        const std::size_t total_blks = rows * blocks;
        for (std::size_t idx = 0; idx < total_blks && all_q4; ++idx) {
            const auto& qs = weights[idx].qs;
            for (std::size_t i = 0; i < 32u; ++i) {
                if (qs[i] < -8 || qs[i] > 7) {
                    all_q4 = false;
                    break;
                }
            }
        }

        const std::size_t words_per_blk = all_q4 ? 4u : 8u;
        const std::size_t qs_words = blocks * words_per_blk * rows;
        const std::size_t sc_words = blocks * rows;
        host_qs_tmp.resize(qs_words);
        host_sc_tmp.resize(sc_words);
        if (all_q4) {
            for (std::size_t r = 0; r < rows; ++r) {
                const Q8_0_Block* rb = weights + r * blocks;
                for (std::size_t b = 0; b < blocks; ++b) {
                    host_sc_tmp[b * rows + r] = rb[b].scale_q8_24;
                    const std::size_t blk_base = b * 4u * rows + r;
                    for (std::size_t w = 0; w < 4u; ++w) {
                        std::uint32_t packed = 0;
                        for (std::size_t k = 0; k < 4u; ++k) {
                            const std::uint32_t lo = static_cast<std::uint32_t>(static_cast<std::uint8_t>(rb[b].qs[w * 8u + k])) & 0x0fu;
                            const std::uint32_t hi = static_cast<std::uint32_t>(static_cast<std::uint8_t>(rb[b].qs[w * 8u + 4u + k])) & 0x0fu;
                            packed |= (lo | (hi << 4u)) << (k * 8u);
                        }
                        host_qs_tmp[blk_base + w * rows] = packed;
                    }
                }
            }
        } else {
            for (std::size_t r = 0; r < rows; ++r) {
                const Q8_0_Block* rb = weights + r * blocks;
                for (std::size_t b = 0; b < blocks; ++b) {
                    host_sc_tmp[b * rows + r] = rb[b].scale_q8_24;
                    const std::size_t blk_base = b * 8u * rows + r;
                    for (std::size_t w = 0; w < 8u; ++w) {
                        std::uint32_t packed = 0;
                        std::memcpy(&packed, rb[b].qs.data() + w * 4u, 4u);
                        host_qs_tmp[blk_base + w * rows] = packed;
                    }
                }
            }
        }

        CachedWeights cw{};
        cw.rows = rows;
        cw.cols = cols;
        cw.fingerprint = fp;
        cw.is_q4 = all_q4;
        if (cuMemAlloc_v2(&cw.d_qs, qs_words * sizeof(std::uint32_t)) != kCudaSuccess) return nullptr;
        if (cuMemAlloc_v2(&cw.d_sc, sc_words * sizeof(std::int32_t)) != kCudaSuccess) {
            cuMemFree_v2(cw.d_qs);
            return nullptr;
        }
        if (cuMemcpyHtoD_v2(cw.d_qs, host_qs_tmp.data(), qs_words * sizeof(std::uint32_t)) != kCudaSuccess ||
            cuMemcpyHtoD_v2(cw.d_sc, host_sc_tmp.data(), sc_words * sizeof(std::int32_t)) != kCudaSuccess) {
            cuMemFree_v2(cw.d_qs);
            cuMemFree_v2(cw.d_sc);
            return nullptr;
        }
        auto [ins_it, inserted] = weights_cache.emplace(weights, cw);
        (void)inserted;
        cached_weight_bytes += qs_words * sizeof(std::uint32_t) + sc_words * sizeof(std::int32_t);
        return &ins_it->second;
    }

    CUdeviceptr get_or_upload_i16_locked(const std::int16_t* data, std::size_t count) {
        if (data == nullptr || count == 0) return 0;
        const std::uint64_t fp = i16_fingerprint(data, count);
        auto it = i16_cache.find(data);
        if (it != i16_cache.end()) {
            if (it->second.count == count && it->second.fingerprint == fp) return it->second.d_ptr;
            if (it->second.d_ptr != 0) cuMemFree_v2(it->second.d_ptr);
            i16_cache.erase(it);
        }
        CUdeviceptr d_ptr = 0;
        if (cuMemAlloc_v2(&d_ptr, count * sizeof(std::int16_t)) != kCudaSuccess) return 0;
        if (cuMemcpyHtoD_v2(d_ptr, data, count * sizeof(std::int16_t)) != kCudaSuccess) {
            cuMemFree_v2(d_ptr);
            return 0;
        }
        i16_cache.emplace(data, CachedI16{d_ptr, count, fp});
        return d_ptr;
    }

    CUdeviceptr get_or_upload_i32_locked(const std::int32_t* data, std::size_t count) {
        if (data == nullptr || count == 0) return 0;
        const std::uint64_t fp = i32_fingerprint(data, count);
        auto it = i32_cache.find(data);
        if (it != i32_cache.end()) {
            if (it->second.count == count && it->second.fingerprint == fp) return it->second.d_ptr;
            if (it->second.d_ptr != 0) cuMemFree_v2(it->second.d_ptr);
            i32_cache.erase(it);
        }
        CUdeviceptr d_ptr = 0;
        if (cuMemAlloc_v2(&d_ptr, count * sizeof(std::int32_t)) != kCudaSuccess) return 0;
        if (cuMemcpyHtoD_v2(d_ptr, data, count * sizeof(std::int32_t)) != kCudaSuccess) {
            cuMemFree_v2(d_ptr);
            return 0;
        }
        i32_cache.emplace(data, CachedI16{d_ptr, count, fp});
        return d_ptr;
    }

    const CachedCanonMask* get_or_upload_canon_mask_locked(const CudaCanonMaskDesc& cm) {
        if (cm.cache_key == nullptr || cm.vocab_size == 0 ||
            cm.static_ban == nullptr || cm.multi_space_ban == nullptr ||
            cm.u_multi_space_end == nullptr || cm.u_accept_v_mask == nullptr ||
            cm.rsp_begin == nullptr || cm.lc_begin == nullptr) {
            return nullptr;
        }
        auto canon_fp = [&]() -> std::uint64_t {
            std::uint64_t h = mix64(cm.vocab_size, cm.static_banned_count);
            h = mix64(h, cm.multi_space_banned_count);
            h = mix64(h, cm.rsp_nodes_count);
            h = mix64(h, cm.lc_entries_count);
            const std::size_t step = cm.vocab_size <= 64u ? 1u : (cm.vocab_size / 32u);
            for (std::size_t i = 0; i < cm.vocab_size; i += step) {
                h = mix64(h, (static_cast<std::uint64_t>(cm.static_ban[i]) << 8) | cm.u_accept_v_mask[i]);
            }
            return h;
        };
        const std::uint64_t fp = canon_fp();
        auto it = canon_cache.find(cm.cache_key);
        if (it != canon_cache.end()) {
            if (it->second.vocab_size == cm.vocab_size && it->second.fingerprint == fp) {
                return &it->second;
            }
            if (it->second.d_static_ban) cuMemFree_v2(it->second.d_static_ban);
            if (it->second.d_multi_space_ban) cuMemFree_v2(it->second.d_multi_space_ban);
            if (it->second.d_u_multi_space_end) cuMemFree_v2(it->second.d_u_multi_space_end);
            if (it->second.d_u_accept_v_mask) cuMemFree_v2(it->second.d_u_accept_v_mask);
            if (it->second.d_rsp_begin) cuMemFree_v2(it->second.d_rsp_begin);
            if (it->second.d_rsp_nodes) cuMemFree_v2(it->second.d_rsp_nodes);
            if (it->second.d_lc_begin) cuMemFree_v2(it->second.d_lc_begin);
            if (it->second.d_lc_entries) cuMemFree_v2(it->second.d_lc_entries);
            canon_cache.erase(it);
        }
        CachedCanonMask c{};
        c.vocab_size = cm.vocab_size;
        c.static_banned_count = cm.static_banned_count;
        c.multi_space_banned_count = cm.multi_space_banned_count;
        c.fingerprint = fp;
        const auto upload_buf = [&](CUdeviceptr& dst, const void* src, std::size_t bytes) -> bool {
            const std::size_t alloc_b = bytes == 0u ? 8u : bytes;
            if (cuMemAlloc_v2(&dst, alloc_b) != kCudaSuccess) return false;
            if (bytes > 0u && cuMemcpyHtoD_v2(dst, src, bytes) != kCudaSuccess) return false;
            return true;
        };
        const bool ok_up =
            upload_buf(c.d_static_ban, cm.static_ban, cm.vocab_size) &&
            upload_buf(c.d_multi_space_ban, cm.multi_space_ban, cm.vocab_size) &&
            upload_buf(c.d_u_multi_space_end, cm.u_multi_space_end, cm.vocab_size) &&
            upload_buf(c.d_u_accept_v_mask, cm.u_accept_v_mask, cm.vocab_size) &&
            upload_buf(c.d_rsp_begin, cm.rsp_begin, cm.rsp_begin_count * sizeof(std::uint32_t)) &&
            upload_buf(c.d_rsp_nodes, cm.rsp_nodes_u32, cm.rsp_nodes_count * 2u * sizeof(std::uint32_t)) &&
            upload_buf(c.d_lc_begin, cm.lc_begin, cm.lc_begin_count * sizeof(std::uint32_t)) &&
            upload_buf(c.d_lc_entries, cm.lc_entries_u32, cm.lc_entries_count * 2u * sizeof(std::uint32_t));
        if (!ok_up) {
            if (c.d_static_ban) cuMemFree_v2(c.d_static_ban);
            if (c.d_multi_space_ban) cuMemFree_v2(c.d_multi_space_ban);
            if (c.d_u_multi_space_end) cuMemFree_v2(c.d_u_multi_space_end);
            if (c.d_u_accept_v_mask) cuMemFree_v2(c.d_u_accept_v_mask);
            if (c.d_rsp_begin) cuMemFree_v2(c.d_rsp_begin);
            if (c.d_rsp_nodes) cuMemFree_v2(c.d_rsp_nodes);
            if (c.d_lc_begin) cuMemFree_v2(c.d_lc_begin);
            if (c.d_lc_entries) cuMemFree_v2(c.d_lc_entries);
            return nullptr;
        }
        auto [ins_it, inserted] = canon_cache.emplace(cm.cache_key, c);
        (void)inserted;
        return &ins_it->second;
    }

    bool launch_tile_dev_locked(CUfunction fn,
                                const CachedWeights& cw,
                                CUdeviceptr out_y,
                                std::uint32_t rows_u32,
                                std::uint32_t blocks_u32,
                                std::uint32_t t_base,
                                std::uint32_t grid_y,
                                unsigned int block_x,
                                unsigned int block_y) {
        const unsigned int grid_x = (rows_u32 + block_x - 1u) / block_x;
        CUdeviceptr p_qs = cw.d_qs;
        CUdeviceptr p_sc = cw.d_sc;
        CUdeviceptr p_xp = d_xp;
        CUdeviceptr p_mode = d_mode;
        CUdeviceptr p_y = out_y;
        void* params[] = {&p_qs, &p_sc, &p_xp, &p_mode, &p_y, &rows_u32, &blocks_u32, &t_base};
        return cuLaunchKernel(fn, grid_x, grid_y, 1u, block_x, block_y, 1u, 0u, stream, params, nullptr) == kCudaSuccess;
    }

    bool launch_matvec_dev_locked(const Q8_0_Block* weights,
                                  std::size_t rows,
                                  std::size_t cols,
                                  CUdeviceptr in_x,
                                  CUdeviceptr out_y,
                                  std::size_t batch) {
        const CachedWeights* cw = get_or_upload_weights_locked(weights, rows, cols);
        if (cw == nullptr) return false;
        const std::size_t blocks = cols / 32u;
        const std::size_t x_elems = batch * cols;
        if (!ensure_dev_bytes_locked(d_xp, d_xp_cap, x_elems * sizeof(std::uint32_t)) ||
            !ensure_dev_bytes_locked(d_mode, d_mode_cap, batch * blocks)) {
            return false;
        }
        std::uint32_t total_quads = static_cast<std::uint32_t>(batch * (cols / 4u));
        {
            constexpr unsigned int kPackThreads = 128u;
            const unsigned int pack_grid = (total_quads + kPackThreads - 1u) / kPackThreads;
            CUdeviceptr p_x = in_x;
            CUdeviceptr p_xp = d_xp;
            CUdeviceptr p_mode = d_mode;
            void* pack_params[] = {&p_x, &p_xp, &p_mode, &total_quads};
            if (cuLaunchKernel(fn_pack, pack_grid, 1u, 1u, kPackThreads, 1u, 1u, 0u, stream, pack_params, nullptr) != kCudaSuccess) {
                return false;
            }
        }

        const std::uint32_t blocks_u32 = static_cast<std::uint32_t>(blocks);
        const std::uint32_t rows_u32 = static_cast<std::uint32_t>(rows);
        const std::uint32_t batch_u32 = static_cast<std::uint32_t>(batch);
        std::uint32_t t_done = 0;
        const bool use_sk4 = (rows <= 1536u && blocks >= 8u);
        CUfunction f_t1 = cw->is_q4 ? fn_q4_t1 : fn_t1;
        CUfunction f_t4 = cw->is_q4 ? fn_q4_t4 : fn_t4;
        CUfunction f_t8 = cw->is_q4 ? fn_q4_t8 : fn_t8;
        CUfunction f_t1_sk4 = cw->is_q4 ? fn_q4_t1_sk4 : fn_t1_sk4;
        CUfunction f_t4_sk4 = cw->is_q4 ? fn_q4_t4_sk4 : fn_t4_sk4;
        if (use_sk4) {
            if (batch_u32 >= 4u) {
                const std::uint32_t n4 = batch_u32 / 4u;
                if (!launch_tile_dev_locked(f_t4_sk4, *cw, out_y, rows_u32, blocks_u32, t_done, n4, 32u, 4u)) return false;
                t_done += n4 * 4u;
            }
            if (t_done < batch_u32) {
                if (!launch_tile_dev_locked(f_t1_sk4, *cw, out_y, rows_u32, blocks_u32, t_done, batch_u32 - t_done, 32u, 4u)) return false;
            }
        } else {
            if (batch_u32 >= 8u) {
                const std::uint32_t n8 = batch_u32 / 8u;
                if (!launch_tile_dev_locked(f_t8, *cw, out_y, rows_u32, blocks_u32, t_done, n8, 64u, 1u)) return false;
                t_done += n8 * 8u;
            }
            if (batch_u32 - t_done >= 4u) {
                if (!launch_tile_dev_locked(f_t4, *cw, out_y, rows_u32, blocks_u32, t_done, 1u, 64u, 1u)) return false;
                t_done += 4u;
            }
            if (t_done < batch_u32) {
                if (!launch_tile_dev_locked(f_t1, *cw, out_y, rows_u32, blocks_u32, t_done, batch_u32 - t_done, 64u, 1u)) return false;
            }
        }
        return true;
    }

    bool launch_rmsnorm_locked(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y,
                               std::uint32_t n, std::uint32_t x_stride, std::uint32_t x_off,
                               std::uint32_t y_stride, std::uint32_t y_off,
                               std::uint32_t heads_per_slot, std::uint32_t total_slots,
                               std::int32_t eps) {
        const unsigned int num_vecs = total_slots * heads_per_slot;
        void* params[] = {&x, &w, &y, &n, &x_stride, &x_off, &y_stride, &y_off, &heads_per_slot, &eps};
        return cuLaunchKernel(fn_rmsnorm, num_vecs, 1u, 1u, 64u, 1u, 1u, 0u, stream, params, nullptr) == kCudaSuccess;
    }

    bool launch_add_sat_locked(CUdeviceptr dst, CUdeviceptr src, std::uint32_t total) {
        constexpr unsigned int kT = 128u;
        const unsigned int grid = (total + kT - 1u) / kT;
        void* params[] = {&dst, &src, &total};
        return cuLaunchKernel(fn_add_sat, grid, 1u, 1u, kT, 1u, 1u, 0u, stream, params, nullptr) == kCudaSuccess;
    }

    bool launch_silu_mul_locked(CUdeviceptr gu, CUdeviceptr out, std::uint32_t ffn, std::uint32_t slots) {
        constexpr unsigned int kT = 128u;
        const unsigned int total = ffn * slots;
        const unsigned int grid = (total + kT - 1u) / kT;
        CUdeviceptr tbl = d_silu_tbl;
        std::int32_t min_o = silu_min_out;
        void* params[] = {&gu, &tbl, &out, &ffn, &slots, &min_o};
        return cuLaunchKernel(fn_silu_mul, grid, 1u, 1u, kT, 1u, 1u, 0u, stream, params, nullptr) == kCudaSuccess;
    }
};

CudaRuntime& runtime() {
    static CudaRuntime* rt = new CudaRuntime();
    return *rt;
}

void destroy_kv_cache_raw(void* ptr) {
    auto* kv = static_cast<CudaKvCache*>(ptr);
    if (kv == nullptr) return;
    if (g_cuda_runtime_active.load(std::memory_order_acquire)) {
        auto& rt = runtime();
        const std::lock_guard<std::mutex> lock(rt.mu);
        if (rt.ok) {
            rt.cuCtxSetCurrent(rt.ctx);
            for (CUdeviceptr p : kv->d_k) {
                if (p != 0) rt.cuMemFree_v2(p);
            }
            for (CUdeviceptr p : kv->d_v) {
                if (p != 0) rt.cuMemFree_v2(p);
            }
            for (CUdeviceptr p : kv->d_k_sh) {
                if (p != 0) rt.cuMemFree_v2(p);
            }
            for (CUdeviceptr p : kv->d_v_sh) {
                if (p != 0) rt.cuMemFree_v2(p);
            }
        }
    }
    delete kv;
}

#endif  // defined(__linux__)

}  // namespace

bool cuda_available() {
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    return rt.init_locked();
#else
    return false;
#endif
}

std::string cuda_device_name() {
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.init_locked()) return {};
    return rt.dev_name;
#else
    return {};
#endif
}

void set_cuda_enabled(bool enabled) {
    if (enabled && !cuda_available()) {
        std::string extra;
#if defined(__linux__)
        {
            auto& rt = runtime();
            const std::lock_guard<std::mutex> lock(rt.mu);
            if (!rt.last_error.empty()) extra = " (" + rt.last_error + ")";
        }
#endif
        throw std::runtime_error("CUDA integer dp4a backend requested (--device cuda) but no SM >= 7.5 GPU / libcuda.so.1 is available" + extra);
    }
    g_cuda_override.store(enabled ? 1 : 0, std::memory_order_release);
}

bool cuda_enabled() {
    const int ov = g_cuda_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    if (env_truthy("HDET1_FORCE_SCALAR")) return false;
    const auto kname = env_kernel_name();
    if (!kname.empty()) {
        if (kname == "cuda" || kname == "gpu") {
            if (!cuda_available()) {
                std::string extra;
#if defined(__linux__)
                {
                    auto& rt = runtime();
                    const std::lock_guard<std::mutex> lock(rt.mu);
                    if (!rt.last_error.empty()) extra = " (" + rt.last_error + ")";
                }
#endif
                throw std::runtime_error("HALO_HDET1_KERNEL=cuda requested but no SM >= 7.5 GPU / libcuda.so.1 is available" + extra);
            }
            return true;
        }
        return false;
    }
    if (env_truthy("HALO_GPU")) {
        return cuda_available();
    }
    return false;
}

std::size_t cuda_kv_budget_bytes(std::size_t est_model_weight_bytes) {
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.init_locked() || rt.cuMemGetInfo_v2 == nullptr) return 0;
    if (rt.cuCtxSetCurrent(rt.ctx) != kCudaSuccess) return 0;
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (rt.cuMemGetInfo_v2(&free_b, &total_b) != kCudaSuccess) return 0;
    const std::size_t remaining_weights =
        est_model_weight_bytes > rt.cached_weight_bytes ? (est_model_weight_bytes - rt.cached_weight_bytes) : 0u;
    const std::size_t reserve = remaining_weights + (std::size_t{512} << 20);
    return free_b > reserve ? (free_b - reserve) : 0u;
#else
    (void)est_model_weight_bytes;
    return 0;
#endif
}

void cuda_evict_weights(const Q8_0_Block* weights) {
    if (weights == nullptr || !g_cuda_runtime_active.load(std::memory_order_acquire)) return;
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.ok) return;
    auto it = rt.weights_cache.find(weights);
    if (it == rt.weights_cache.end()) return;
    rt.cuCtxSetCurrent(rt.ctx);
    const std::size_t words_per_blk = it->second.is_q4 ? 4u : 8u;
    const std::size_t bytes =
        it->second.rows * (it->second.cols / 32u) * (words_per_blk * sizeof(std::uint32_t) + sizeof(std::int32_t));
    rt.cached_weight_bytes = rt.cached_weight_bytes > bytes ? (rt.cached_weight_bytes - bytes) : 0u;
    if (it->second.d_qs != 0) rt.cuMemFree_v2(it->second.d_qs);
    if (it->second.d_sc != 0) rt.cuMemFree_v2(it->second.d_sc);
    rt.weights_cache.erase(it);
#endif
}

void cuda_evict_i16(const std::int16_t* ptr) {
    if (ptr == nullptr || !g_cuda_runtime_active.load(std::memory_order_acquire)) return;
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.ok) return;
    auto it = rt.i16_cache.find(ptr);
    if (it == rt.i16_cache.end()) return;
    rt.cuCtxSetCurrent(rt.ctx);
    if (it->second.d_ptr != 0) rt.cuMemFree_v2(it->second.d_ptr);
    rt.i16_cache.erase(it);
#endif
}

void cuda_evict_i32(const std::int32_t* ptr) {
    if (ptr == nullptr || !g_cuda_runtime_active.load(std::memory_order_acquire)) return;
#if defined(__linux__)
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.ok) return;
    auto it = rt.i32_cache.find(ptr);
    if (it == rt.i32_cache.end()) return;
    rt.cuCtxSetCurrent(rt.ctx);
    if (it->second.d_ptr != 0) rt.cuMemFree_v2(it->second.d_ptr);
    rt.i32_cache.erase(it);
#endif
}

bool cuda_matvec_batch_q8_0_q16_15_wide(const Q8_0_Block* weights,
                                        std::size_t rows,
                                        std::size_t cols,
                                        const std::int32_t* const* xs,
                                        std::int32_t* const* ys,
                                        std::size_t batch) {
#if defined(__linux__)
    if (rows == 0 || batch == 0 || cols == 0 || (cols % 32u) != 0) return false;
    if (rows > 0x7fffffffu || cols > 0x7fffffffu || batch > 0x7fffffffu) return false;
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.init_locked()) return false;
    if (rt.cuCtxSetCurrent(rt.ctx) != kCudaSuccess) return false;

    const std::size_t blocks = cols / 32u;
    const std::size_t x_elems = batch * cols;
    const std::size_t y_elems = batch * rows;
    if (!rt.ensure_staging_locked(x_elems, batch * blocks, y_elems)) return false;

    for (std::size_t t = 0; t < batch; ++t) {
        std::memcpy(rt.h_x + t * cols, xs[t], cols * sizeof(std::int32_t));
    }
    struct StreamSyncGuard {
        CudaRuntime* r;
        bool synced = false;
        ~StreamSyncGuard() {
            if (!synced && r != nullptr && r->stream != nullptr && r->cuStreamSynchronize != nullptr) {
                (void)r->cuStreamSynchronize(r->stream);
            }
        }
    };
    StreamSyncGuard sync_guard{&rt, false};
    if (rt.cuMemcpyHtoDAsync_v2(rt.d_x, rt.h_x, x_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess) {
        return false;
    }
    if (!rt.launch_matvec_dev_locked(weights, rows, cols, rt.d_x, rt.d_y, batch)) return false;
    if (rt.cuMemcpyDtoHAsync_v2(rt.h_y, rt.d_y, y_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess) {
        return false;
    }
    sync_guard.synced = true;
    if (rt.cuStreamSynchronize(rt.stream) != kCudaSuccess) return false;

    for (std::size_t t = 0; t < batch; ++t) {
        std::memcpy(ys[t], rt.h_y + t * rows, rows * sizeof(std::int32_t));
    }
    return true;
#else
    (void)weights;
    (void)rows;
    (void)cols;
    (void)xs;
    (void)ys;
    (void)batch;
    return false;
#endif
}

std::shared_ptr<void> cuda_create_kv_cache(std::size_t num_layers,
                                           std::size_t batch_cap,
                                           std::size_t kv_heads,
                                           std::size_t max_ctx,
                                           std::size_t head_dim,
                                           bool quarot_i16) {
#if defined(__linux__)
    if (num_layers == 0 || batch_cap == 0 || kv_heads == 0 || max_ctx == 0) return nullptr;
    if (head_dim != 64u && head_dim != 128u) return nullptr;
    if (quarot_i16 && head_dim != 64u) return nullptr;
    if (max_ctx > 4096u) return nullptr;
    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.init_locked()) return nullptr;
    if (rt.cuCtxSetCurrent(rt.ctx) != kCudaSuccess) return nullptr;

    auto* kv = new CudaKvCache();
    kv->num_layers = num_layers;
    kv->batch_cap = batch_cap;
    kv->kv_heads = kv_heads;
    kv->max_ctx = max_ctx;
    kv->head_dim = head_dim;
    kv->quarot_i16 = quarot_i16;
    kv->d_k.assign(num_layers, 0);
    kv->d_v.assign(num_layers, 0);
    if (quarot_i16) {
        kv->d_k_sh.assign(num_layers, 0);
        kv->d_v_sh.assign(num_layers, 0);
    }

    const std::size_t elem_bytes = quarot_i16 ? sizeof(std::int16_t) : sizeof(std::int32_t);
    const std::size_t layer_bytes = batch_cap * kv_heads * max_ctx * head_dim * elem_bytes;
    const std::size_t shift_bytes = batch_cap * kv_heads * max_ctx;
    for (std::size_t l = 0; l < num_layers; ++l) {
        const bool ok_alloc =
            rt.cuMemAlloc_v2(&kv->d_k[l], layer_bytes) == kCudaSuccess &&
            rt.cuMemAlloc_v2(&kv->d_v[l], layer_bytes) == kCudaSuccess &&
            (!quarot_i16 || (rt.cuMemAlloc_v2(&kv->d_k_sh[l], shift_bytes) == kCudaSuccess &&
                             rt.cuMemAlloc_v2(&kv->d_v_sh[l], shift_bytes) == kCudaSuccess));
        if (!ok_alloc) {
            for (std::size_t j = 0; j <= l; ++j) {
                if (kv->d_k[j] != 0) rt.cuMemFree_v2(kv->d_k[j]);
                if (kv->d_v[j] != 0) rt.cuMemFree_v2(kv->d_v[j]);
                if (quarot_i16 && kv->d_k_sh[j] != 0) rt.cuMemFree_v2(kv->d_k_sh[j]);
                if (quarot_i16 && kv->d_v_sh[j] != 0) rt.cuMemFree_v2(kv->d_v_sh[j]);
            }
            delete kv;
            return nullptr;
        }
    }
    return std::shared_ptr<void>(kv, &destroy_kv_cache_raw);
#else
    (void)num_layers;
    (void)batch_cap;
    (void)kv_heads;
    (void)max_ctx;
    (void)head_dim;
    (void)quarot_i16;
    return nullptr;
#endif
}

bool cuda_forward_resident(void* kv_cache_ptr,
                           const CudaForwardDesc& desc,
                           const std::uint32_t* slot_lanes,
                           const std::uint32_t* slot_pos,
                           std::size_t total_slots,
                           const std::int32_t* const* hidden_in,
                           std::int32_t* const* logits_in_out,
                           std::int32_t* const* logits_out,
                           std::int32_t* const* tap_out,
                           const CudaV4CodeReq* v4_code) {
#if defined(__linux__)
    if (kv_cache_ptr == nullptr || total_slots == 0) return false;
    if (desc.head_dim != 64u && desc.head_dim != 128u) return false;
    if (desc.max_ctx > 4096u) return false;
    if (v4_code != nullptr) {
        if (v4_code->inputs == nullptr || v4_code->out == nullptr || v4_code->freq_total == 0) return false;
        if (v4_code->canon_mask != nullptr &&
            (v4_code->prev_tokens == nullptr || v4_code->canon_mask->vocab_size != desc.vocab)) {
            return false;
        }
    }
    const auto* kv = static_cast<const CudaKvCache*>(kv_cache_ptr);
    if (kv->num_layers != desc.num_layers || kv->kv_heads != desc.kv_heads ||
        kv->max_ctx != desc.max_ctx || kv->head_dim != desc.head_dim ||
        kv->batch_cap < desc.batch_cap) {
        return false;
    }

    auto& rt = runtime();
    const std::lock_guard<std::mutex> lock(rt.mu);
    if (!rt.init_locked()) return false;
    if (rt.cuCtxSetCurrent(rt.ctx) != kCudaSuccess) return false;

    const std::size_t dim = desc.dim;
    const std::size_t q_dim = (desc.q_dim != 0u) ? desc.q_dim : desc.dim;
    const std::size_t ffn = desc.ffn;
    const std::size_t kv_dim = desc.kv_heads * desc.head_dim;
    const std::size_t qkv_dim = q_dim + 2u * kv_dim;
    const std::size_t gu_dim = 2u * ffn;
    const std::size_t hidden_elems = total_slots * dim;
    const std::size_t ctx_elems = total_slots * q_dim;
    const std::size_t logits_elems = total_slots * desc.vocab;
    const bool want_host_logits = (v4_code == nullptr);

    if (!rt.ensure_host_pinned_locked(rt.h_x, rt.h_x_cap, hidden_elems) ||
        (want_host_logits && !rt.ensure_host_pinned_locked(rt.h_lin, rt.h_lin_cap, hidden_elems)) ||
        (want_host_logits && !rt.ensure_host_pinned_locked(rt.h_y, rt.h_y_cap, logits_elems)) ||
        !rt.ensure_host_pinned_locked(rt.h_meta, rt.h_meta_cap, total_slots * 2u) ||
        !rt.ensure_dev_bytes_locked(rt.d_hidden, rt.d_hidden_cap, hidden_elems * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_norm, rt.d_norm_cap, hidden_elems * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_qkv, rt.d_qkv_cap, total_slots * qkv_dim * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_ctx, rt.d_ctx_cap, ctx_elems * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_proj, rt.d_proj_cap, hidden_elems * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_gu, rt.d_gu_cap, total_slots * gu_dim * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_ffn_act, rt.d_ffn_act_cap, total_slots * ffn * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_logits_in, rt.d_logits_in_cap, hidden_elems * sizeof(std::int32_t)) ||
        !rt.ensure_dev_bytes_locked(rt.d_y, rt.d_y_cap, logits_elems * sizeof(std::int32_t))) {
        return false;
    }
    const CachedCanonMask* gpu_cm = nullptr;
    if (v4_code != nullptr) {
        if (!rt.ensure_host_pinned_locked(rt.h_v4_in, rt.h_v4_in_cap, total_slots) ||
            !rt.ensure_host_pinned_locked(rt.h_v4_out, rt.h_v4_out_cap, total_slots * 3u) ||
            !rt.ensure_dev_bytes_locked(rt.d_v4_freq, rt.d_v4_freq_cap, logits_elems * sizeof(std::uint32_t)) ||
            !rt.ensure_dev_bytes_locked(rt.d_v4_rem, rt.d_v4_rem_cap, logits_elems * sizeof(std::uint64_t)) ||
            !rt.ensure_dev_bytes_locked(rt.d_v4_in, rt.d_v4_in_cap, total_slots * sizeof(std::uint32_t)) ||
            !rt.ensure_dev_bytes_locked(rt.d_v4_out, rt.d_v4_out_cap, total_slots * 3u * sizeof(std::uint32_t))) {
            return false;
        }
        if (v4_code->canon_mask != nullptr) {
            gpu_cm = rt.get_or_upload_canon_mask_locked(*v4_code->canon_mask);
            if (gpu_cm == nullptr ||
                !rt.ensure_host_pinned_locked(rt.h_v4_prev, rt.h_v4_prev_cap, total_slots) ||
                !rt.ensure_dev_bytes_locked(rt.d_v4_prev, rt.d_v4_prev_cap, total_slots * sizeof(std::int32_t)) ||
                !rt.ensure_dev_bytes_locked(rt.d_v4_banned, rt.d_v4_banned_cap, logits_elems) ||
                !rt.ensure_dev_bytes_locked(rt.d_v4_valid_n, rt.d_v4_valid_n_cap, total_slots * sizeof(std::uint32_t))) {
                return false;
            }
        }
    }
    if (total_slots > rt.d_meta_cap) {
        const std::size_t nc = std::max<std::size_t>(total_slots, rt.d_meta_cap * 2u);
        if (rt.d_lanes != 0) rt.cuMemFree_v2(rt.d_lanes);
        if (rt.d_pos != 0) rt.cuMemFree_v2(rt.d_pos);
        rt.d_lanes = 0;
        rt.d_pos = 0;
        rt.d_meta_cap = 0;
        if (rt.cuMemAlloc_v2(&rt.d_lanes, nc * sizeof(std::uint32_t)) != kCudaSuccess ||
            rt.cuMemAlloc_v2(&rt.d_pos, nc * sizeof(std::uint32_t)) != kCudaSuccess) {
            return false;
        }
        rt.d_meta_cap = nc;
    }
    const bool want_tap = (tap_out != nullptr && desc.tap_layer >= 0 &&
                           static_cast<std::size_t>(desc.tap_layer) < desc.num_layers);
    if (want_tap && !rt.ensure_host_pinned_locked(rt.h_tap, rt.h_tap_cap, hidden_elems)) return false;

    struct StreamSyncGuard {
        CudaRuntime* r;
        bool synced = false;
        ~StreamSyncGuard() {
            if (!synced && r != nullptr && r->stream != nullptr && r->cuStreamSynchronize != nullptr) {
                (void)r->cuStreamSynchronize(r->stream);
            }
        }
    };
    StreamSyncGuard sync_guard{&rt, false};

    const std::size_t rope_elems = desc.rope_ctx * (desc.head_dim / 2u);
    const CUdeviceptr d_rope_cos = rt.get_or_upload_i16_locked(desc.rope_cos, rope_elems);
    const CUdeviceptr d_rope_sin = rt.get_or_upload_i16_locked(desc.rope_sin, rope_elems);
    const CUdeviceptr d_out_norm = rt.get_or_upload_i32_locked(desc.output_norm, dim);
    if (d_rope_cos == 0 || d_rope_sin == 0 || d_out_norm == 0) return false;

    for (std::size_t s = 0; s < total_slots; ++s) {
        std::memcpy(rt.h_x + s * dim, hidden_in[s], dim * sizeof(std::int32_t));
        rt.h_meta[s] = slot_lanes[s];
        rt.h_meta[total_slots + s] = slot_pos[s];
    }
    if (rt.cuMemcpyHtoDAsync_v2(rt.d_hidden, rt.h_x, hidden_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess ||
        rt.cuMemcpyHtoDAsync_v2(rt.d_lanes, rt.h_meta, total_slots * sizeof(std::uint32_t), rt.stream) != kCudaSuccess ||
        rt.cuMemcpyHtoDAsync_v2(rt.d_pos, rt.h_meta + total_slots, total_slots * sizeof(std::uint32_t), rt.stream) != kCudaSuccess) {
        return false;
    }

    const auto slots_u32 = static_cast<std::uint32_t>(total_slots);
    const auto dim_u32 = static_cast<std::uint32_t>(dim);
    const auto q_dim_u32 = static_cast<std::uint32_t>(q_dim);
    const auto ffn_u32 = static_cast<std::uint32_t>(ffn);
    const auto kv_dim_u32 = static_cast<std::uint32_t>(kv_dim);
    const auto qkv_dim_u32 = static_cast<std::uint32_t>(qkv_dim);
    const auto heads_u32 = static_cast<std::uint32_t>(desc.heads);
    const auto kv_heads_u32 = static_cast<std::uint32_t>(desc.kv_heads);
    const auto gqa_u32 = static_cast<std::uint32_t>(desc.heads / desc.kv_heads);
    const auto hd_u32 = static_cast<std::uint32_t>(desc.head_dim);
    const auto max_ctx_u32 = static_cast<std::uint32_t>(desc.max_ctx);
    const std::uint32_t neox_u32 = desc.neox_rope ? 1u : 0u;
    const unsigned int attn_smem_bytes = static_cast<unsigned int>(2560u + desc.max_ctx * sizeof(std::uint32_t));

    for (std::size_t l = 0; l < desc.num_layers; ++l) {
        const auto& ld = desc.layers[l];
        const CUdeviceptr d_an = rt.get_or_upload_i32_locked(ld.attn_norm, dim);
        const CUdeviceptr d_fn = rt.get_or_upload_i32_locked(ld.ffn_norm, dim);
        if (d_an == 0 || d_fn == 0) return false;

        // 1. Attention RMSNorm: d_hidden -> d_norm
        if (!rt.launch_rmsnorm_locked(rt.d_hidden, d_an, rt.d_norm, dim_u32, dim_u32, 0u, dim_u32, 0u, 1u, slots_u32, desc.eps_q6_24)) {
            return false;
        }
        // 2. QKV matvec: d_norm -> d_qkv
        if (!rt.launch_matvec_dev_locked(ld.qkv, qkv_dim, dim, rt.d_norm, rt.d_qkv, total_slots)) return false;

        // 3. Optional per-head QK-Norm (in-place on d_qkv)
        if (ld.q_norm != nullptr) {
            const CUdeviceptr d_qn = rt.get_or_upload_i32_locked(ld.q_norm, desc.head_dim);
            if (d_qn == 0) return false;
            if (!rt.launch_rmsnorm_locked(rt.d_qkv, d_qn, rt.d_qkv, hd_u32, qkv_dim_u32, 0u, qkv_dim_u32, 0u, heads_u32, slots_u32, desc.eps_q6_24)) {
                return false;
            }
        }
        if (ld.k_norm != nullptr) {
            const CUdeviceptr d_kn = rt.get_or_upload_i32_locked(ld.k_norm, desc.head_dim);
            if (d_kn == 0) return false;
            if (!rt.launch_rmsnorm_locked(rt.d_qkv, d_kn, rt.d_qkv, hd_u32, qkv_dim_u32, q_dim_u32, qkv_dim_u32, q_dim_u32, kv_heads_u32, slots_u32, desc.eps_q6_24)) {
                return false;
            }
        }

        // 4 & 5. Fused Q/K RoPE + KV cache write + exact 128-bit GQA attention
        if (kv->quarot_i16) {
            {
                CUdeviceptr p_qkv = rt.d_qkv;
                CUdeviceptr p_rc = d_rope_cos;
                CUdeviceptr p_rs = d_rope_sin;
                CUdeviceptr p_ln = rt.d_lanes;
                CUdeviceptr p_ps = rt.d_pos;
                CUdeviceptr p_kc = kv->d_k[l];
                CUdeviceptr p_vc = kv->d_v[l];
                CUdeviceptr p_ksh = kv->d_k_sh[l];
                CUdeviceptr p_vsh = kv->d_v_sh[l];
                std::uint32_t qd_p = q_dim_u32, kvd_p = kv_dim_u32, qkvd_p = qkv_dim_u32;
                std::uint32_t h_p = heads_u32, kvh_p = kv_heads_u32, mc_p = max_ctx_u32, nx_p = neox_u32;
                void* params[] = {&p_qkv, &p_rc, &p_rs, &p_ln, &p_ps, &p_kc, &p_vc, &p_ksh, &p_vsh,
                                  &qd_p, &kvd_p, &qkvd_p, &h_p, &kvh_p, &mc_p, &nx_p};
                const unsigned int total_heads = heads_u32 + 2u * kv_heads_u32;
                if (rt.cuLaunchKernel(rt.fn_rope_quarot_kv, total_heads, slots_u32, 1u, 64u, 1u, 1u, 0u, rt.stream, params, nullptr) != kCudaSuccess) {
                    return false;
                }
            }
            {
                CUdeviceptr p_qkv = rt.d_qkv;
                CUdeviceptr p_kc = kv->d_k[l];
                CUdeviceptr p_vc = kv->d_v[l];
                CUdeviceptr p_ksh = kv->d_k_sh[l];
                CUdeviceptr p_vsh = kv->d_v_sh[l];
                CUdeviceptr p_ln = rt.d_lanes;
                CUdeviceptr p_ps = rt.d_pos;
                CUdeviceptr p_exp = rt.d_exp2_tbl;
                CUdeviceptr p_ctx = rt.d_ctx;
                std::uint32_t d_p = q_dim_u32, qkvd_p = qkv_dim_u32, kvh_p = kv_heads_u32;
                std::uint32_t gqa_p = gqa_u32, mc_p = max_ctx_u32;
                std::int32_t sc_p = desc.attn_scale_log2e_q16;
                void* params[] = {&p_qkv, &p_kc, &p_vc, &p_ksh, &p_vsh, &p_ln, &p_ps, &p_exp, &p_ctx,
                                  &d_p, &qkvd_p, &kvh_p, &gqa_p, &mc_p, &sc_p};
                if (rt.cuLaunchKernel(rt.fn_attn_quarot, heads_u32, slots_u32, 1u, 128u, 1u, 1u, attn_smem_bytes, rt.stream, params, nullptr) != kCudaSuccess) {
                    return false;
                }
            }
        } else {
            {
                CUdeviceptr p_qkv = rt.d_qkv;
                CUdeviceptr p_rc = d_rope_cos;
                CUdeviceptr p_rs = d_rope_sin;
                CUdeviceptr p_ln = rt.d_lanes;
                CUdeviceptr p_ps = rt.d_pos;
                CUdeviceptr p_kc = kv->d_k[l];
                CUdeviceptr p_vc = kv->d_v[l];
                std::uint32_t qd_p = q_dim_u32, kvd_p = kv_dim_u32, qkvd_p = qkv_dim_u32;
                std::uint32_t h_p = heads_u32, kvh_p = kv_heads_u32, hd_p = hd_u32, mc_p = max_ctx_u32, nx_p = neox_u32;
                void* params[] = {&p_qkv, &p_rc, &p_rs, &p_ln, &p_ps, &p_kc, &p_vc,
                                  &qd_p, &kvd_p, &qkvd_p, &h_p, &kvh_p, &hd_p, &mc_p, &nx_p};
                if (rt.cuLaunchKernel(rt.fn_rope_kv, slots_u32, 1u, 1u, 128u, 1u, 1u, 0u, rt.stream, params, nullptr) != kCudaSuccess) {
                    return false;
                }
            }
            {
                CUdeviceptr p_qkv = rt.d_qkv;
                CUdeviceptr p_kc = kv->d_k[l];
                CUdeviceptr p_vc = kv->d_v[l];
                CUdeviceptr p_ln = rt.d_lanes;
                CUdeviceptr p_ps = rt.d_pos;
                CUdeviceptr p_exp = rt.d_exp2_tbl;
                CUdeviceptr p_ctx = rt.d_ctx;
                std::uint32_t d_p = q_dim_u32, qkvd_p = qkv_dim_u32, kvh_p = kv_heads_u32;
                std::uint32_t gqa_p = gqa_u32, hd_p = hd_u32, mc_p = max_ctx_u32;
                std::int32_t sc_p = desc.attn_scale_log2e_q16;
                void* params[] = {&p_qkv, &p_kc, &p_vc, &p_ln, &p_ps, &p_exp, &p_ctx,
                                  &d_p, &qkvd_p, &kvh_p, &gqa_p, &hd_p, &mc_p, &sc_p};
                if (rt.cuLaunchKernel(rt.fn_attn, heads_u32, slots_u32, 1u, 128u, 1u, 1u, attn_smem_bytes, rt.stream, params, nullptr) != kCudaSuccess) {
                    return false;
                }
            }
        }

        // 6. Output projection: d_ctx -> d_proj; residual add: d_hidden += d_proj
        if (!rt.launch_matvec_dev_locked(ld.o, dim, q_dim, rt.d_ctx, rt.d_proj, total_slots)) return false;
        if (!rt.launch_add_sat_locked(rt.d_hidden, rt.d_proj, static_cast<std::uint32_t>(hidden_elems))) return false;

        // 7. FFN RMSNorm: d_hidden -> d_norm
        if (!rt.launch_rmsnorm_locked(rt.d_hidden, d_fn, rt.d_norm, dim_u32, dim_u32, 0u, dim_u32, 0u, 1u, slots_u32, desc.eps_q6_24)) {
            return false;
        }
        // 8. Fused gate_up matvec -> SiLU*up -> ffn_down -> residual add
        if (!rt.launch_matvec_dev_locked(ld.gate_up, gu_dim, dim, rt.d_norm, rt.d_gu, total_slots)) return false;
        if (!rt.launch_silu_mul_locked(rt.d_gu, rt.d_ffn_act, ffn_u32, slots_u32)) return false;
        if (!rt.launch_matvec_dev_locked(ld.ffn_down, dim, ffn, rt.d_ffn_act, rt.d_proj, total_slots)) return false;
        if (!rt.launch_add_sat_locked(rt.d_hidden, rt.d_proj, static_cast<std::uint32_t>(hidden_elems))) return false;

        if (want_tap && l == static_cast<std::size_t>(desc.tap_layer)) {
            if (rt.cuMemcpyDtoHAsync_v2(rt.h_tap, rt.d_hidden, hidden_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess) {
                return false;
            }
        }
    }

    // Final output RMSNorm: d_hidden -> d_logits_in
    if (!rt.launch_rmsnorm_locked(rt.d_hidden, d_out_norm, rt.d_logits_in, dim_u32, dim_u32, 0u, dim_u32, 0u, 1u, slots_u32, desc.eps_q6_24)) {
        return false;
    }
    // LM head matvec: d_logits_in -> d_y
    if (!rt.launch_matvec_dev_locked(desc.lm_head, desc.vocab, dim, rt.d_logits_in, rt.d_y, total_slots)) return false;

    if (v4_code != nullptr) {
        std::memcpy(rt.h_v4_in, v4_code->inputs, total_slots * sizeof(std::uint32_t));
        if (rt.cuMemcpyHtoDAsync_v2(rt.d_v4_in, rt.h_v4_in, total_slots * sizeof(std::uint32_t), rt.stream) != kCudaSuccess) {
            return false;
        }
        CUdeviceptr p_ban = 0;
        CUdeviceptr p_vn = 0;
        if (gpu_cm != nullptr) {
            std::memcpy(rt.h_v4_prev, v4_code->prev_tokens, total_slots * sizeof(std::int32_t));
            if (rt.cuMemcpyHtoDAsync_v2(rt.d_v4_prev, rt.h_v4_prev, total_slots * sizeof(std::int32_t), rt.stream) != kCudaSuccess) {
                return false;
            }
            CUdeviceptr p_pt = rt.d_v4_prev;
            CUdeviceptr p_sb = gpu_cm->d_static_ban;
            CUdeviceptr p_mb = gpu_cm->d_multi_space_ban;
            CUdeviceptr p_ume = gpu_cm->d_u_multi_space_end;
            CUdeviceptr p_ua = gpu_cm->d_u_accept_v_mask;
            CUdeviceptr p_rb = gpu_cm->d_rsp_begin;
            CUdeviceptr p_rn = gpu_cm->d_rsp_nodes;
            CUdeviceptr p_lb = gpu_cm->d_lc_begin;
            CUdeviceptr p_le = gpu_cm->d_lc_entries;
            CUdeviceptr p_ob = rt.d_v4_banned;
            CUdeviceptr p_ov = rt.d_v4_valid_n;
            auto n_p = static_cast<std::uint32_t>(desc.vocab);
            std::uint32_t sc_p = gpu_cm->static_banned_count;
            std::uint32_t mc_p = gpu_cm->multi_space_banned_count;
            void* fb_params[] = {&p_pt, &p_sb, &p_mb, &p_ume, &p_ua, &p_rb, &p_rn, &p_lb, &p_le,
                                 &p_ob, &p_ov, &n_p, &sc_p, &mc_p};
            if (rt.cuLaunchKernel(rt.fn_v4_fill_banned, slots_u32, 1u, 1u, 256u, 1u, 1u, 0u, rt.stream, fb_params, nullptr) != kCudaSuccess) {
                return false;
            }
            p_ban = rt.d_v4_banned;
            p_vn = rt.d_v4_valid_n;
        }
        {
            CUdeviceptr p_log = rt.d_y;
            CUdeviceptr p_exp = rt.d_exp2_tbl;
            CUdeviceptr p_ft = rt.d_v4_freq;
            CUdeviceptr p_rt = rt.d_v4_rem;
            CUdeviceptr p_in = rt.d_v4_in;
            CUdeviceptr p_out = rt.d_v4_out;
            auto n_p = static_cast<std::uint32_t>(desc.vocab);
            std::uint32_t ftot_p = v4_code->freq_total;
            std::uint32_t dm_p = v4_code->decode_mode ? 1u : 0u;
            void* c_params[] = {&p_log, &p_ban, &p_vn, &p_exp, &p_ft, &p_rt, &p_in, &p_out, &n_p, &ftot_p, &dm_p};
            if (rt.cuLaunchKernel(rt.fn_v4_code, slots_u32, 1u, 1u, 256u, 1u, 1u, 0u, rt.stream, c_params, nullptr) != kCudaSuccess) {
                return false;
            }
        }
        if (rt.cuMemcpyDtoHAsync_v2(rt.h_v4_out, rt.d_v4_out, total_slots * 3u * sizeof(std::uint32_t), rt.stream) != kCudaSuccess) {
            return false;
        }
        sync_guard.synced = true;
        if (rt.cuStreamSynchronize(rt.stream) != kCudaSuccess) {
            return false;
        }
        for (std::size_t s = 0; s < total_slots; ++s) {
            v4_code->out[s].sym = rt.h_v4_out[s * 3u + 0u];
            v4_code->out[s].lo = rt.h_v4_out[s * 3u + 1u];
            v4_code->out[s].freq = rt.h_v4_out[s * 3u + 2u];
        }
        return true;
    }

    if (rt.cuMemcpyDtoHAsync_v2(rt.h_lin, rt.d_logits_in, hidden_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess ||
        rt.cuMemcpyDtoHAsync_v2(rt.h_y, rt.d_y, logits_elems * sizeof(std::int32_t), rt.stream) != kCudaSuccess) {
        return false;
    }
    sync_guard.synced = true;
    if (rt.cuStreamSynchronize(rt.stream) != kCudaSuccess) {
        return false;
    }

    for (std::size_t s = 0; s < total_slots; ++s) {
        std::memcpy(logits_in_out[s], rt.h_lin + s * dim, dim * sizeof(std::int32_t));
        std::memcpy(logits_out[s], rt.h_y + s * desc.vocab, desc.vocab * sizeof(std::int32_t));
        if (want_tap) {
            std::memcpy(tap_out[s], rt.h_tap + s * dim, dim * sizeof(std::int32_t));
        }
    }
    return true;
#else
    (void)kv_cache_ptr;
    (void)desc;
    (void)slot_lanes;
    (void)slot_pos;
    (void)total_slots;
    (void)hidden_in;
    (void)logits_in_out;
    (void)logits_out;
    (void)tap_out;
    (void)v4_code;
    return false;
#endif
}

}  // namespace halo::hdet1::intk
