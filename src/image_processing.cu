/**
 * @file image_processing.cu
 * @brief GPU-accelerated image processing kernels using CUDA
 * 
 * Implements four image processing operations using custom CUDA kernels:
 * 1. Histogram Equalization - shared memory atomics + prefix sum
 * 2. Sobel Edge Detection - shared memory tiled convolution
 * 3. Gaussian Blur - separable 1D convolutions with halos
 * 4. Adaptive Thresholding - Otsu's method with GPU histogram
 * 
 * All operations work on 8-bit grayscale images.
 * 
 * @author Rahul
 * @date 2026
 */

#include "image_processing.h"
#include "timer.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cfloat>

// ============================================================================
// Constants
// ============================================================================

#define BLOCK_SIZE 16
#define HISTOGRAM_BINS 256
#define GAUSSIAN_RADIUS 2
#define GAUSSIAN_DIAMETER (2 * GAUSSIAN_RADIUS + 1)

// ============================================================================
// 1. HISTOGRAM EQUALIZATION
// ============================================================================

/**
 * @brief Compute 256-bin histogram using shared memory atomics
 * 
 * Each block computes a local histogram in shared memory, then
 * atomically adds to the global histogram. This reduces global
 * memory contention significantly.
 */
__global__ void histogram_kernel(const uint8_t* input, unsigned int* histogram,
                                  int width, int height) {
    __shared__ unsigned int local_hist[HISTOGRAM_BINS];
    
    // Initialize shared memory histogram
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    if (tid < HISTOGRAM_BINS) {
        local_hist[tid] = 0;
    }
    __syncthreads();
    
    // Each thread processes one pixel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        uint8_t pixel = input[y * width + x];
        atomicAdd(&local_hist[pixel], 1);
    }
    __syncthreads();
    
    // Merge local histogram to global
    if (tid < HISTOGRAM_BINS) {
        atomicAdd(&histogram[tid], local_hist[tid]);
    }
}

/**
 * @brief Inclusive prefix sum (scan) for CDF computation
 * 
 * Simple single-block scan for 256 elements.
 * Uses Blelloch scan algorithm.
 */
__global__ void prefix_sum_kernel(unsigned int* histogram, unsigned int* cdf, int n) {
    __shared__ unsigned int temp[HISTOGRAM_BINS];
    
    int tid = threadIdx.x;
    if (tid < n) {
        temp[tid] = histogram[tid];
    }
    __syncthreads();
    
    // Up-sweep (reduce) phase
    for (int stride = 1; stride < n; stride *= 2) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < n) {
            temp[index] += temp[index - stride];
        }
        __syncthreads();
    }
    
    // Set last element to identity for exclusive scan
    if (tid == 0) {
        temp[n - 1] = 0;
    }
    __syncthreads();
    
    // Down-sweep phase
    for (int stride = n / 2; stride > 0; stride /= 2) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < n) {
            unsigned int t = temp[index - stride];
            temp[index - stride] = temp[index];
            temp[index] += t;
        }
        __syncthreads();
    }
    
    if (tid < n) {
        cdf[tid] = temp[tid];
    }
}

/**
 * @brief Apply histogram equalization mapping to each pixel
 */
__global__ void equalize_kernel(const uint8_t* input, uint8_t* output,
                                 const unsigned int* cdf,
                                 unsigned int cdf_min, int total_pixels,
                                 int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * width + x;
        uint8_t pixel = input[idx];
        
        // Equalization formula: round(((cdf[v] - cdf_min) / (total - cdf_min)) * 255)
        float numerator = (float)(cdf[pixel] - cdf_min);
        float denominator = (float)(total_pixels - cdf_min);
        float equalized = (numerator / denominator) * 255.0f;
        
        output[idx] = (uint8_t)fminf(fmaxf(equalized, 0.0f), 255.0f);
    }
}

void gpu_histogram_equalize(const uint8_t* d_input, uint8_t* d_output,
                            int width, int height, float* elapsed_ms) {
    GpuTimer timer;
    int total_pixels = width * height;
    
    // Allocate device memory for histogram and CDF
    unsigned int *d_histogram, *d_cdf;
    CUDA_CHECK(cudaMalloc(&d_histogram, HISTOGRAM_BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_cdf, HISTOGRAM_BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_histogram, 0, HISTOGRAM_BINS * sizeof(unsigned int)));
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    
    timer.start();
    
    // Step 1: Compute histogram
    histogram_kernel<<<grid, block>>>(d_input, d_histogram, width, height);
    
    // Step 2: Compute CDF via prefix sum
    prefix_sum_kernel<<<1, HISTOGRAM_BINS>>>(d_histogram, d_cdf, HISTOGRAM_BINS);
    
    // Step 3: Find CDF minimum (copy back histogram to find first non-zero)
    unsigned int h_cdf[HISTOGRAM_BINS];
    CUDA_CHECK(cudaMemcpy(h_cdf, d_cdf, HISTOGRAM_BINS * sizeof(unsigned int), 
                          cudaMemcpyDeviceToHost));
    unsigned int cdf_min = 0;
    for (int i = 0; i < HISTOGRAM_BINS; i++) {
        if (h_cdf[i] > 0) {
            cdf_min = h_cdf[i];
            break;
        }
    }
    
    // Step 4: Apply equalization
    equalize_kernel<<<grid, block>>>(d_input, d_output, d_cdf, cdf_min, 
                                      total_pixels, width, height);
    
    timer.stop();
    *elapsed_ms = timer.elapsed_ms();
    
    CUDA_CHECK(cudaFree(d_histogram));
    CUDA_CHECK(cudaFree(d_cdf));
}

// ============================================================================
// 2. SOBEL EDGE DETECTION
// ============================================================================

/**
 * @brief Sobel edge detection using shared memory tiling
 * 
 * Uses 3x3 Sobel operators for horizontal (Gx) and vertical (Gy)
 * gradient computation. Gradient magnitude = sqrt(Gx^2 + Gy^2).
 * 
 * Shared memory tile includes a 1-pixel halo border for the 3x3 kernel.
 */
__global__ void sobel_kernel(const uint8_t* input, uint8_t* output,
                              int width, int height) {
    // Shared memory tile with halo
    __shared__ float tile[BLOCK_SIZE + 2][BLOCK_SIZE + 2];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;
    
    // Load center pixel
    int shared_x = tx + 1;
    int shared_y = ty + 1;
    
    if (x < width && y < height) {
        tile[shared_y][shared_x] = (float)input[y * width + x];
    } else {
        tile[shared_y][shared_x] = 0.0f;
    }
    
    // Load halo pixels (border threads load extra pixels)
    // Left column
    if (tx == 0) {
        int hx = x - 1;
        tile[shared_y][0] = (hx >= 0 && y < height) ? (float)input[y * width + hx] : 0.0f;
    }
    // Right column
    if (tx == blockDim.x - 1 || x == width - 1) {
        int hx = x + 1;
        tile[shared_y][shared_x + 1] = (hx < width && y < height) ? (float)input[y * width + hx] : 0.0f;
    }
    // Top row
    if (ty == 0) {
        int hy = y - 1;
        tile[0][shared_x] = (hy >= 0 && x < width) ? (float)input[hy * width + x] : 0.0f;
    }
    // Bottom row
    if (ty == blockDim.y - 1 || y == height - 1) {
        int hy = y + 1;
        tile[shared_y + 1][shared_x] = (hy < height && x < width) ? (float)input[hy * width + x] : 0.0f;
    }
    // Corners
    if (tx == 0 && ty == 0) {
        int hx = x - 1, hy = y - 1;
        tile[0][0] = (hx >= 0 && hy >= 0) ? (float)input[hy * width + hx] : 0.0f;
    }
    if ((tx == blockDim.x - 1 || x == width - 1) && ty == 0) {
        int hx = x + 1, hy = y - 1;
        tile[0][shared_x + 1] = (hx < width && hy >= 0) ? (float)input[hy * width + hx] : 0.0f;
    }
    if (tx == 0 && (ty == blockDim.y - 1 || y == height - 1)) {
        int hx = x - 1, hy = y + 1;
        tile[shared_y + 1][0] = (hx >= 0 && hy < height) ? (float)input[hy * width + hx] : 0.0f;
    }
    if ((tx == blockDim.x - 1 || x == width - 1) && (ty == blockDim.y - 1 || y == height - 1)) {
        int hx = x + 1, hy = y + 1;
        tile[shared_y + 1][shared_x + 1] = (hx < width && hy < height) ? (float)input[hy * width + hx] : 0.0f;
    }
    
    __syncthreads();
    
    if (x < width && y < height) {
        // Sobel Gx kernel: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        float gx = -tile[shared_y - 1][shared_x - 1] + tile[shared_y - 1][shared_x + 1]
                  - 2.0f * tile[shared_y][shared_x - 1] + 2.0f * tile[shared_y][shared_x + 1]
                  - tile[shared_y + 1][shared_x - 1] + tile[shared_y + 1][shared_x + 1];
        
        // Sobel Gy kernel: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        float gy = -tile[shared_y - 1][shared_x - 1] - 2.0f * tile[shared_y - 1][shared_x]
                  - tile[shared_y - 1][shared_x + 1]
                  + tile[shared_y + 1][shared_x - 1] + 2.0f * tile[shared_y + 1][shared_x]
                  + tile[shared_y + 1][shared_x + 1];
        
        // Gradient magnitude
        float magnitude = sqrtf(gx * gx + gy * gy);
        output[y * width + x] = (uint8_t)fminf(magnitude, 255.0f);
    }
}

void gpu_sobel_edge(const uint8_t* d_input, uint8_t* d_output,
                    int width, int height, float* elapsed_ms) {
    GpuTimer timer;
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    
    timer.start();
    sobel_kernel<<<grid, block>>>(d_input, d_output, width, height);
    timer.stop();
    
    *elapsed_ms = timer.elapsed_ms();
}

// ============================================================================
// 3. GAUSSIAN BLUR (Separable 5x5)
// ============================================================================

// Gaussian kernel weights for sigma=1.0, radius=2
__constant__ float d_gaussian_kernel[GAUSSIAN_DIAMETER] = {
    0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f
};

/**
 * @brief Horizontal pass of separable Gaussian blur
 * 
 * Each thread loads a row segment into shared memory (with halo),
 * then applies the 1D Gaussian kernel horizontally.
 */
__global__ void gaussian_horizontal_kernel(const uint8_t* input, float* temp,
                                            int width, int height) {
    __shared__ float row[BLOCK_SIZE + 2 * GAUSSIAN_RADIUS];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    int tx = threadIdx.x;
    
    // Load center pixels
    int shared_x = tx + GAUSSIAN_RADIUS;
    if (x < width && y < height) {
        row[shared_x] = (float)input[y * width + x];
    } else {
        row[shared_x] = 0.0f;
    }
    
    // Load left halo
    if (tx < GAUSSIAN_RADIUS) {
        int hx = x - GAUSSIAN_RADIUS;
        row[tx] = (hx >= 0 && y < height) ? (float)input[y * width + hx] : 0.0f;
    }
    
    // Load right halo
    if (tx >= blockDim.x - GAUSSIAN_RADIUS) {
        int hx = x + GAUSSIAN_RADIUS;
        row[shared_x + GAUSSIAN_RADIUS] = (hx < width && y < height) ? (float)input[y * width + hx] : 0.0f;
    }
    
    __syncthreads();
    
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; k++) {
            sum += row[shared_x + k] * d_gaussian_kernel[k + GAUSSIAN_RADIUS];
        }
        temp[y * width + x] = sum;
    }
}

/**
 * @brief Vertical pass of separable Gaussian blur
 * 
 * Each thread loads a column segment into shared memory (with halo),
 * then applies the 1D Gaussian kernel vertically.
 */
__global__ void gaussian_vertical_kernel(const float* temp, uint8_t* output,
                                          int width, int height) {
    __shared__ float col[BLOCK_SIZE + 2 * GAUSSIAN_RADIUS];
    
    int x = blockIdx.x;
    int y = blockIdx.y * blockDim.x + threadIdx.x;  // reuse blockDim.x for y
    int ty = threadIdx.x;
    
    int shared_y = ty + GAUSSIAN_RADIUS;
    if (x < width && y < height) {
        col[shared_y] = temp[y * width + x];
    } else {
        col[shared_y] = 0.0f;
    }
    
    // Load top halo
    if (ty < GAUSSIAN_RADIUS) {
        int hy = y - GAUSSIAN_RADIUS;
        col[ty] = (hy >= 0 && x < width) ? temp[hy * width + x] : 0.0f;
    }
    
    // Load bottom halo
    if (ty >= blockDim.x - GAUSSIAN_RADIUS) {
        int hy = y + GAUSSIAN_RADIUS;
        col[shared_y + GAUSSIAN_RADIUS] = (hy < height && x < width) ? temp[hy * width + x] : 0.0f;
    }
    
    __syncthreads();
    
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; k++) {
            sum += col[shared_y + k] * d_gaussian_kernel[k + GAUSSIAN_RADIUS];
        }
        output[y * width + x] = (uint8_t)fminf(fmaxf(sum, 0.0f), 255.0f);
    }
}

void gpu_gaussian_blur(const uint8_t* d_input, uint8_t* d_output,
                       int width, int height, float* elapsed_ms) {
    GpuTimer timer;
    
    // Temporary buffer for intermediate horizontal pass result
    float* d_temp;
    CUDA_CHECK(cudaMalloc(&d_temp, width * height * sizeof(float)));
    
    // Horizontal pass: 1D blocks along rows
    dim3 h_block(BLOCK_SIZE);
    dim3 h_grid((width + h_block.x - 1) / h_block.x, height);
    
    // Vertical pass: 1D blocks along columns
    dim3 v_block(BLOCK_SIZE);
    dim3 v_grid(width, (height + v_block.x - 1) / v_block.x);
    
    timer.start();
    gaussian_horizontal_kernel<<<h_grid, h_block>>>(d_input, d_temp, width, height);
    gaussian_vertical_kernel<<<v_grid, v_block>>>(d_temp, d_output, width, height);
    timer.stop();
    
    *elapsed_ms = timer.elapsed_ms();
    
    CUDA_CHECK(cudaFree(d_temp));
}

// ============================================================================
// 4. ADAPTIVE THRESHOLDING (Otsu's Method)
// ============================================================================

/**
 * @brief Apply binary threshold to image
 */
__global__ void threshold_apply_kernel(const uint8_t* input, uint8_t* output,
                                        int threshold, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = (input[idx] > threshold) ? 255 : 0;
    }
}

void gpu_threshold(const uint8_t* d_input, uint8_t* d_output,
                   int width, int height, float* elapsed_ms) {
    GpuTimer timer;
    int total_pixels = width * height;
    
    // Step 1: Compute histogram on GPU
    unsigned int* d_histogram;
    CUDA_CHECK(cudaMalloc(&d_histogram, HISTOGRAM_BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_histogram, 0, HISTOGRAM_BINS * sizeof(unsigned int)));
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    
    timer.start();
    
    histogram_kernel<<<grid, block>>>(d_input, d_histogram, width, height);
    
    // Copy histogram back to host for Otsu computation
    unsigned int h_hist[HISTOGRAM_BINS];
    CUDA_CHECK(cudaMemcpy(h_hist, d_histogram, HISTOGRAM_BINS * sizeof(unsigned int),
                          cudaMemcpyDeviceToHost));
    
    // Step 2: Otsu's method - find optimal threshold
    // Maximize inter-class variance: sigma_b^2 = w0 * w1 * (mu0 - mu1)^2
    int best_threshold = 0;
    float max_variance = -1.0f;
    
    for (int t = 0; t < HISTOGRAM_BINS; t++) {
        float w0 = 0, w1 = 0, sum0 = 0, sum1 = 0;
        
        for (int i = 0; i <= t; i++) {
            w0 += h_hist[i];
            sum0 += i * h_hist[i];
        }
        for (int i = t + 1; i < HISTOGRAM_BINS; i++) {
            w1 += h_hist[i];
            sum1 += i * h_hist[i];
        }
        
        if (w0 == 0 || w1 == 0) continue;
        
        float mu0 = sum0 / w0;
        float mu1 = sum1 / w1;
        float variance = w0 * w1 * (mu0 - mu1) * (mu0 - mu1);
        
        if (variance > max_variance) {
            max_variance = variance;
            best_threshold = t;
        }
    }
    
    printf("    Otsu threshold: %d\n", best_threshold);
    
    // Step 3: Apply threshold on GPU
    threshold_apply_kernel<<<grid, block>>>(d_input, d_output, best_threshold, width, height);
    
    timer.stop();
    *elapsed_ms = timer.elapsed_ms();
    
    CUDA_CHECK(cudaFree(d_histogram));
}
