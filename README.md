# PMPP — CUDA exercises

My solutions to the exercises in **Programming Massively Parallel Processors:
A Hands-on Approach** by Wen-mei Hwu, David Kirk and Izzat El Hajj, written in
CUDA C.

Each example takes a real image as input, runs a kernel from the book on the
GPU, writes the result as a PNG, and compares it against a plain CPU
implementation of the same algorithm.

## What's inside

| Folder | Chapter | Description |
|---|---|---|
| [`pmpp_grayscale/`](pmpp_grayscale/) | 2–3 | Converts an RGB image to grayscale |
| [`pmpp_blur/`](pmpp_blur/) | 3 | Applies a box blur to a grayscale image |
| [`vendor/`](vendor/) | — | [stb](https://github.com/nothings/stb) headers used to load and save images |

Every chapter folder is self-contained, with its own `Makefile`.

## Requirements

- An NVIDIA GPU
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (developed with 13.3)
- A host C++ compiler supported by your CUDA version (developed with `g++-15`)

## Build and run

```sh
git clone git@github.com:nikpopesku/pmpp.git
cd pmpp/pmpp_grayscale
make
./grayscale input.jpg output.png
```

The blur example works the same way:

```sh
cd pmpp_blur
make
./blur input.jpg output.png
```

The programs print the image size, kernel time and bandwidth, and how many
pixels differ from the CPU result.

No sample images are included in the repository; use any JPG or PNG you
have.

### Building for a different GPU or compiler

The Makefiles default to `sm_120` (RTX 50-series) and `g++-15`. Override
them on the command line:

```sh
make ARCH=sm_86          # use your GPU's compute capability
make CCBIN=g++-14        # use a host compiler your CUDA version accepts
```

## A note on results

The GPU and CPU outputs can differ by 1 (out of 255) on a small number of
pixels. This is expected: the GPU compiler uses fused multiply-add
instructions, which round slightly differently from the CPU. See
[`pmpp_grayscale/README.md`](pmpp_grayscale/README.md) for details and how to
build a bit-exact version.

## Tested on

- NVIDIA GeForce RTX 5070 Laptop GPU (Blackwell, 8 GB)
- CUDA 13.3, `g++-15`
- Arch Linux
