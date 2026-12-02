# TensorC

A lightweight, dependency-free tensor library written in C, designed for efficient numerical and field processing in embedded applications.

TensorC provides a simple API for contiguous, multidimensional `float` tensors, with a focus on portability, predictable memory usage, and embedding into other applications.

## Features

- Up to 4 tensor dimensions (`TENSOR_MAX_DIMS`)
- Contiguous `float32` data storage
- Tensor shape and metadata validation
- Consistent operation status codes and readable status messages
- Elementwise arithmetic:
  - Addition (`tensor_add`)
  - Subtraction (`tensor_sub`)
  - Multiplication (`tensor_mul`)
  - Division (`tensor_div`)
- Scalar operations:
  - Scaling (`tensor_scale`)
  - Negation (`tensor_neg`)
  - Absolute value (`tensor_abs`)
- Reduction operations:
  - Dot product (`tensor_dot`)
  - Sum (`tensor_sum`)
  - Minimum (`tensor_min`)
  - Maximum (`tensor_max`)
- Tensor utilities:
  - Fill (`tensor_fill`)
  - Shape comparison (`tensor_same_shape`)
  - Tensor validation (`tensor_validate`)
- Exact in-place operations where supported
- Private scalar-kernel implementations retained as a portable reference and fallback
- AVX2 kernels for addition, subtraction, multiplication, and scaling
- Runtime AVX2 CPU feature detection and scalar fallback
- Standalone unit tests with no external testing framework

## API Examples

```c
tensor_add(&a, &b, &out);
tensor_mul(&a, &b, &out);
tensor_scale(&a, 2.0f, &out);
```

The public API validates tensor metadata, shapes, and data pointers before invoking an internal implementation. Addition, subtraction, multiplication, and scaling select AVX2 kernels at runtime when the CPU supports AVX2; otherwise, they use the scalar kernels. Division, negation, and absolute value currently use scalar kernels.

## Project Status

**Current release: 0.3.0**

Version 0.3.0 adds AVX2 implementations for selected elementwise operations, runtime CPU feature detection, and scalar fallback for CPUs without AVX2 support. The scalar kernels remain available as the portable reference implementation.

## Build

The commands below use Clang and run from the project root. The AVX2 compiler flag is applied **only** when compiling `src/tensor_avx2.c`. Do not apply `-mavx2` to `tensor.c` or the test source, as those files must remain safe to run on systems without AVX2.

### Optimized static library and unit tests

```bash
mkdir -p build

clang -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    -c src/tensor.c -o build/tensor.o

clang -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    -c src/tensor_scalar.c -o build/tensor_scalar.o

clang -std=c11 -O2 -Wall -Wextra -Wpedantic -mavx2 \
    -Iinclude -Isrc \
    -c src/tensor_avx2.c -o build/tensor_avx2.o

ar rcs build/libtensor.a \
    build/tensor.o \
    build/tensor_scalar.o \
    build/tensor_avx2.o

clang -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    tests/test.c -Lbuild -ltensor -lm \
    -o build/test
```

Run the optimized test suite:

```bash
./build/test
```

### AddressSanitizer and UndefinedBehaviorSanitizer

Keep sanitizer outputs in their own directory and use a separate executable. The AVX2 translation unit must still be compiled with `-mavx2`; the sanitizer flags are applied to every translation unit and again at link time.

```bash
mkdir -p build/sanitize

clang -std=c11 -g -O1 \
    -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -Iinclude -Isrc \
    -c src/tensor.c -o build/sanitize/tensor.o

clang -std=c11 -g -O1 \
    -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -Iinclude -Isrc \
    -c src/tensor_scalar.c -o build/sanitize/tensor_scalar.o

clang -std=c11 -g -O1 -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -mavx2 \
    -Iinclude -Isrc \
    -c src/tensor_avx2.c -o build/sanitize/tensor_avx2.o

clang -std=c11 -g -O1 \
    -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -Iinclude -Isrc \
    -c tests/test.c -o build/sanitize/test.o

clang -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    build/sanitize/tensor.o \
    build/sanitize/tensor_scalar.o \
    build/sanitize/tensor_avx2.o \
    build/sanitize/test.o \
    -lm -o build/sanitize/test-sanitize
```

Run the sanitizer test suite:

```bash
./build/sanitize/test-sanitize
```

The direct AVX2 tests check CPU support before calling AVX2 functions. The public API also performs runtime dispatch, falling back to scalar kernels when AVX2 is unavailable. The AVX2 object can therefore be present in the executable without forcing the rest of the program to be compiled for AVX2.

## Testing

The test suite covers:

- Tensor validation and invalid arguments
- Elementwise arithmetic and scalar operations
- Reduction operations
- Empty tensors and zero-dimensional scalar tensors
- Exact in-place operations
- Multidimensional tensors
- NaN and infinity behavior for absolute value
- Vector-boundary-sized inputs, including lengths around multiples of eight
- Comparisons between public operations and private scalar reference kernels
- Direct AVX2 kernel comparisons against scalar reference results
- Direct AVX2 boundary-size tests, including zero-length inputs and vector remainders
- Direct AVX2 in-place addition

The optimized Clang build contains **132 tests** in the development environment. Run the sanitizer build separately to check the current AVX2-enabled sources under AddressSanitizer and UndefinedBehaviorSanitizer.

## Design Goals

- Minimal external dependencies
- Portable C implementation
- Simple, predictable API
- Explicit memory management by the application
- Scalar reference kernels retained as a portable baseline
- SIMD acceleration without changing the public API
- Runtime CPU feature detection with a safe scalar fallback
- Suitable for embedding into other applications

## Roadmap

- **0.2.0 Scalar Operations and Validation Baseline:** foundational tensor operations, validation, scalar-kernel separation, and expanded tests.
- **0.3.0 AVX2 Acceleration:** AVX2 kernels for selected elementwise operations, runtime CPU feature detection, scalar fallback, and direct AVX2 kernel tests.
- **Next:** further optimization and an expanded library of kernels, i.e. softmax, matmul, etc.
