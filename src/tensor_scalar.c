
#include "tensor_internal.h"

#include <math.h>

void tensor_add_scalar(
    const float *a, const float *b, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = a[i] + b[i];
}

void tensor_sub_scalar(
    const float *a, const float *b, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = a[i] - b[i];
}

void tensor_mul_scalar(
    const float *a, const float *b, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = a[i] * b[i];
}

void tensor_div_scalar(
    const float *a, const float *b, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = a[i] / b[i];
}

void tensor_scale_scalar(
    const float *a, float scalar, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = a[i] * scalar;
}

void tensor_neg_scalar(
    const float *a, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = -a[i];
}

void tensor_abs_scalar(
    const float *a, float *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        out[i] = fabsf(a[i]);
}
