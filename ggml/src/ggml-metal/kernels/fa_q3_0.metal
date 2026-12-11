#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    half

#define FA_TYPES_F32 \
    half,  \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_q3_0_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q3_0, 8, dequantize_q3_0, block_q3_0, 8, dequantize_q3_0, 128, 128>;

#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32
