#ifndef TENSOR_INTERNAL_H
#define TENSOR_INTERNAL_H

#include <stddef.h>

void tensor_add_avx2(
    const float *a, const float *b, float *out, size_t size);

void tensor_sub_avx2(
    const float *a, const float *b, float *out, size_t size);

void tensor_mul_avx2(
    const float *a, const float *b, float *out, size_t size);

void tensor_scale_avx2(
    const float *a, float scalar, float *out, size_t size);

/* Binary operations */
void tensor_add_scalar(
    const float *a,
    const float *b,
    float *out,
    size_t size
);

void tensor_sub_scalar(
    const float *a,
    const float *b,
    float *out,
    size_t size
);

void tensor_mul_scalar(
    const float *a,
    const float *b,
    float *out,
    size_t size
);

void tensor_div_scalar(
    const float *a,
    const float *b,
    float *out,
    size_t size
);

/* Unary operations */
void tensor_scale_scalar(
    const float *a,
    float scalar,
    float *out,
    size_t size
);

void tensor_neg_scalar(
    const float *a,
    float *out,
    size_t size
);

void tensor_abs_scalar(
    const float *a,
    float *out,
    size_t size
);

#endif
