#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

#define FA_TYPES_F32 \
    half, \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q3_0_dk128_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q3_0, 32, dequantize_q3_0_t4, block_q3_0, 32, dequantize_q3_0_t4, 128, 128, 4, 4>;

#undef FA_TYPES
#undef FA_TYPES_F32

