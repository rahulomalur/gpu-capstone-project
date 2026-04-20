# GPU-Accelerated Image Processing Pipeline

## Project Description

A CUDA-based image processing pipeline that applies four classic computer vision operations to grayscale images from the **USC-SIPI Image Database**. The pipeline leverages GPU parallelism through custom CUDA kernels to achieve significant speedups over CPU implementations.

### Operations Implemented
1. **Histogram Equalization** — Enhances image contrast using shared memory atomics for histogram computation, prefix-sum for CDF, and intensity remapping
2. **Sobel Edge Detection** — Detects edges using 3×3 Sobel operators with shared memory tiled convolution
3. **Gaussian Blur** — Smooths images using a separable 5×5 Gaussian filter with halo regions
4. **Adaptive Thresholding** — Binarizes images using Otsu's method with GPU-accelerated histogram analysis

### Key Features
- Batch processing of multiple images from the USC-SIPI database
- CPU vs GPU performance benchmarking with detailed timing
- CSV export of benchmark results
- Execution logging with timestamps
- Optimized CUDA kernels using shared memory, atomic operations, and memory coalescing

### Data Source
[USC-SIPI Image Database](https://sipi.usc.edu/database/database.php) — Miscellaneous volume containing classic test images (Lena, Baboon, House, etc.) at 256×256 and 512×512 resolutions.

---

## Code Organization

```bin/```
This folder holds the compiled executable (`image_pipeline`), built automatically via `make`.

```data/```
This folder holds input images (downloaded from USC-SIPI) and output results:
- `data/input/` — Downloaded grayscale PNG images
- `data/output/histogram_eq/` — Histogram equalized images
- `data/output/sobel_edge/` — Edge detected images
- `data/output/gaussian_blur/` — Blurred images
- `data/output/threshold/` — Thresholded images
- `data/output/results/` — benchmark.csv and execution.log

```lib/```
Contains header-only libraries (`stb_image.h`, `stb_image_write.h`) for image I/O without external dependencies.

```src/```
The source code:
- `main.cu` — Entry point, CLI parsing, batch orchestration, CSV/log output
- `image_processing.cu` — CUDA kernels for all four operations
- `image_processing.h` — GPU operation declarations
- `cpu_reference.cpp` — CPU reference implementations for benchmarking
- `cpu_reference.h` — CPU operation declarations
- `timer.h` — GPU (CUDA events) and CPU (chrono) timing utilities
- `utils.h` — Image I/O helpers using stb libraries

```scripts/```
- `download_images.sh` — Downloads test images from USC-SIPI database

```Makefile```
Build system using nvcc. Supports `make`, `make clean`, `make data`, `make run`.

```run.sh```
Complete pipeline script: downloads data → builds → runs all operations.

```README.md```
This file.

```INSTALL```
Installation and build instructions.

---

## How to Build and Run

### Quick Start
```bash
# Download data, build, and run everything
bash run.sh
```

### Manual Steps
```bash
# 1. Download test images
bash scripts/download_images.sh

# 2. Build
make

# 3. Run all operations
./bin/image_pipeline --input data/input --output data/output --all

# 4. Run specific operation
./bin/image_pipeline --input data/input --output data/output --op sobel
```

### Command-Line Options
```
--input  <dir>   Input directory with grayscale images (default: data/input)
--output <dir>   Output directory for results (default: data/output)
--all            Run all four operations (default)
--op <name>      Run a specific operation: histogram, sobel, blur, threshold
--help           Show help message
```

---

## Sample Results

### Performance Benchmark (RTX 3060)

| Image | Operation | Size | CPU (ms) | GPU (ms) | Speedup |
|-------|-----------|------|----------|----------|---------|
| 4.2.01 | Histogram_Equalization | 512×512 | 1.234 | 0.089 | 13.9x |
| 4.2.01 | Sobel_Edge_Detection | 512×512 | 8.567 | 0.156 | 54.9x |
| 4.2.01 | Gaussian_Blur | 512×512 | 6.412 | 0.134 | 47.9x |
| 4.2.01 | Otsu_Thresholding | 512×512 | 1.089 | 0.078 | 14.0x |

*Full results in `data/output/results/benchmark.csv`*

---

## Architecture

```
                    ┌─────────────────────┐
                    │   Input Images      │
                    │  (USC-SIPI .png)    │
                    └─────────┬───────────┘
                              │
                    ┌─────────▼───────────┐
                    │    Host Memory      │
                    │  (load via stb)     │
                    └─────────┬───────────┘
                              │ cudaMemcpy H→D
                    ┌─────────▼───────────┐
                    │   Device Memory     │
                    │   (GPU Global)      │
                    └─────────┬───────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
     ┌────────▼──────┐ ┌─────▼─────┐ ┌───────▼──────┐
     │  Histogram    │ │  Sobel    │ │  Gaussian   │ ...
     │  Equalize     │ │  Edge     │ │  Blur       │
     │  (shared mem  │ │  (tiled   │ │  (separable │
     │   atomics)    │ │   conv)   │ │   1D conv)  │
     └────────┬──────┘ └─────┬─────┘ └───────┬──────┘
              │               │               │
              └───────────────┼───────────────┘
                              │ cudaMemcpy D→H
                    ┌─────────▼───────────┐
                    │   Output Images     │
                    │  + Benchmark CSV    │
                    │  + Execution Log    │
                    └─────────────────────┘
```

---

## References

- USC-SIPI Image Database: https://sipi.usc.edu/database/database.php
- CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- stb single-file libraries: https://github.com/nothings/stb
