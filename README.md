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
- Private scalar-kernel implementations separated from the public API
- Standalone unit tests with no external testing framework

## API Examples

```c
tensor_add(&a, &b, &out);
tensor_mul(&a, &b, &out);
tensor_scale(&a, 2.0f, &out);
```

Operations use straightforward scalar C kernels. For example:

```c
for (size_t i = 0; i < size; ++i)
    out[i] = a[i] + b[i];
```

The public operations validate tensor metadata, shapes, and data pointers before invoking the corresponding internal scalar kernel.

## Project Status

**Current release: 0.2.0 — Scalar Operations and Validation Baseline**

The current implementation provides the foundational tensor operations using standard C scalar kernels. The public API is separated from the private scalar implementation layer, establishing a reference implementation for future optimized backends.

## Build

From the project root, compile the library sources:

```bash
cc -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    -c src/tensor.c -o tensor.o

cc -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    -c src/tensor_scalar.c -o tensor_scalar.o
```

Create a static library:

```bash
ar rcs libtensor.a tensor.o tensor_scalar.o
```

Compile and link the unit tests:

```bash
cc -std=c11 -O2 -Wall -Wextra -Wpedantic \
    -Iinclude -Isrc \
    tests/test.c -L. -ltensor -lm -o test
```

Run:

```bash
./test
```

## Testing

The current test suite covers:

- Tensor validation and invalid arguments
- Elementwise arithmetic and scalar operations
- Reduction operations
- Empty tensors and zero-dimensional scalar tensors
- Exact in-place operations
- Multidimensional tensors
- NaN and infinity behavior for absolute value
- Vector-boundary-sized inputs, including lengths around multiples of eight
- Comparisons between public operations and the private scalar kernels

The current suite contains **83 tests**. The scalar optimized build (`-O2`) and the AddressSanitizer/UndefinedBehaviorSanitizer build have both passed all 83 tests in the development environment.

Run a sanitizer build:

```bash
cc -std=c11 -g -O1 \
    -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -Iinclude -Isrc \
    src/tensor.c src/tensor_scalar.c tests/test.c \
    -lm -o test-sanitize

./test-sanitize
```

## Design Goals

- Minimal external dependencies
- Portable C implementation
- Simple, predictable API
- Explicit memory management by the application
- Scalar reference kernels retained as a portable baseline
- SIMD acceleration without changing the public API
- Suitable for embedding into other applications

## Roadmap

- **0.2.0 — Scalar Operations and Validation Baseline:** current release; foundational tensor operations, validation, scalar-kernel separation, and expanded tests.
- **Next milestone — AVX2 acceleration:** introduce AVX2 kernels for selected elementwise operations, retain scalar fallback, and add runtime CPU feature detection.
