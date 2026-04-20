/**
 * @file cpu_reference.cpp
 * @brief CPU reference implementations for benchmarking against GPU
 * 
 * These are straightforward single-threaded CPU implementations of
 * the same four image processing operations. Used to measure GPU
 * speedup factors.
 * 
 * @author Rahul
 * @date 2026
 */

#include "cpu_reference.h"
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <cstdio>

// ============================================================================
// CPU Histogram Equalization
// ============================================================================

void cpu_histogram_equalize(const uint8_t* input, uint8_t* output,
                            int width, int height, float* elapsed_ms) {
    auto start = std::chrono::high_resolution_clock::now();
    
    int total = width * height;
    
    // Step 1: Compute histogram
    unsigned int hist[256] = {0};
    for (int i = 0; i < total; i++) {
        hist[input[i]]++;
    }
    
    // Step 2: Compute CDF
    unsigned int cdf[256];
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + hist[i];
    }
    
    // Find minimum non-zero CDF value
    unsigned int cdf_min = 0;
    for (int i = 0; i < 256; i++) {
        if (cdf[i] > 0) {
            cdf_min = cdf[i];
            break;
        }
    }
    
    // Step 3: Apply equalization
    for (int i = 0; i < total; i++) {
        float val = ((float)(cdf[input[i]] - cdf_min) / (float)(total - cdf_min)) * 255.0f;
        output[i] = (uint8_t)std::min(std::max(val, 0.0f), 255.0f);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    *elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0f;
}

// ============================================================================
// CPU Sobel Edge Detection
// ============================================================================

void cpu_sobel_edge(const uint8_t* input, uint8_t* output,
                    int width, int height, float* elapsed_ms) {
    auto start = std::chrono::high_resolution_clock::now();
    
    // Sobel kernels
    const int gx_kernel[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int gy_kernel[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float gx = 0.0f, gy = 0.0f;
            
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int ny = y + ky;
                    int nx = x + kx;
                    
                    // Clamp to border
                    ny = std::max(0, std::min(ny, height - 1));
                    nx = std::max(0, std::min(nx, width - 1));
                    
                    float pixel = (float)input[ny * width + nx];
                    gx += pixel * gx_kernel[ky + 1][kx + 1];
                    gy += pixel * gy_kernel[ky + 1][kx + 1];
                }
            }
            
            float magnitude = sqrtf(gx * gx + gy * gy);
            output[y * width + x] = (uint8_t)std::min(magnitude, 255.0f);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    *elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0f;
}

// ============================================================================
// CPU Gaussian Blur (5x5 Separable)
// ============================================================================

void cpu_gaussian_blur(const uint8_t* input, uint8_t* output,
                       int width, int height, float* elapsed_ms) {
    auto start = std::chrono::high_resolution_clock::now();
    
    const float kernel[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
    const int radius = 2;
    
    // Temporary buffer for horizontal pass
    float* temp = new float[width * height];
    
    // Horizontal pass
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; k++) {
                int nx = std::max(0, std::min(x + k, width - 1));
                sum += (float)input[y * width + nx] * kernel[k + radius];
            }
            temp[y * width + x] = sum;
        }
    }
    
    // Vertical pass
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; k++) {
                int ny = std::max(0, std::min(y + k, height - 1));
                sum += temp[ny * width + x] * kernel[k + radius];
            }
            output[y * width + x] = (uint8_t)std::min(std::max(sum, 0.0f), 255.0f);
        }
    }
    
    delete[] temp;
    
    auto end = std::chrono::high_resolution_clock::now();
    *elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0f;
}

// ============================================================================
// CPU Adaptive Thresholding (Otsu's Method)
// ============================================================================

void cpu_threshold(const uint8_t* input, uint8_t* output,
                   int width, int height, float* elapsed_ms) {
    auto start = std::chrono::high_resolution_clock::now();
    
    int total = width * height;
    
    // Step 1: Compute histogram
    unsigned int hist[256] = {0};
    for (int i = 0; i < total; i++) {
        hist[input[i]]++;
    }
    
    // Step 2: Otsu's method
    int best_threshold = 0;
    float max_variance = -1.0f;
    
    for (int t = 0; t < 256; t++) {
        float w0 = 0, w1 = 0, sum0 = 0, sum1 = 0;
        
        for (int i = 0; i <= t; i++) {
            w0 += hist[i];
            sum0 += i * hist[i];
        }
        for (int i = t + 1; i < 256; i++) {
            w1 += hist[i];
            sum1 += i * hist[i];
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
    
    // Step 3: Apply threshold
    for (int i = 0; i < total; i++) {
        output[i] = (input[i] > best_threshold) ? 255 : 0;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    *elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0f;
}
