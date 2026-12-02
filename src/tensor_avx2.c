#include "tensor_internal.h"

#include <immintrin.h>

void tensor_add_avx2(
    const float *a, const float *b, float *out, size_t size)
{
    size_t i = 0;

    for (; size - i >= 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 result = _mm256_add_ps(va, vb);

        _mm256_storeu_ps(out + i, result);
    }

    for (; i < size; i++) {
        out[i] = a[i] + b[i];
    }
}

void tensor_sub_avx2(
    const float *a, const float *b, float *out, size_t size)
{
    size_t i = 0;

    for (; size - i >= 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 result = _mm256_sub_ps(va, vb);

        _mm256_storeu_ps(out + i, result);
    }

    for (; i < size; i++) {
        out[i] = a[i] - b[i];
    }
}

void tensor_mul_avx2(
    const float *a, const float *b, float *out, size_t size)
{
    size_t i = 0;

    for (; size - i >= 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 result = _mm256_mul_ps(va, vb);

        _mm256_storeu_ps(out + i, result);
    }

    for (; i < size; i++) {
        out[i] = a[i] * b[i];
    }
}

void tensor_scale_avx2(
    const float *a, float scalar, float *out, size_t size)
{
    size_t i = 0;
    __m256 factor = _mm256_set1_ps(scalar);

    for (; size - i >= 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 result = _mm256_mul_ps(va, factor);

        _mm256_storeu_ps(out + i, result);
    }

    for (; i < size; i++) {
        out[i] = a[i] * scalar;
    }
}
