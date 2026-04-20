/**
 * @file cpu_reference.h
 * @brief CPU reference implementations for image processing operations
 * 
 * Provides CPU-only versions of the same four operations implemented
 * on the GPU, used for performance comparison benchmarking.
 */

#ifndef CPU_REFERENCE_H
#define CPU_REFERENCE_H

#include <cstdint>

/**
 * @brief CPU Histogram Equalization
 */
void cpu_histogram_equalize(const uint8_t* input, uint8_t* output,
                            int width, int height, float* elapsed_ms);

/**
 * @brief CPU Sobel Edge Detection
 */
void cpu_sobel_edge(const uint8_t* input, uint8_t* output,
                    int width, int height, float* elapsed_ms);

/**
 * @brief CPU Gaussian Blur (5x5 separable)
 */
void cpu_gaussian_blur(const uint8_t* input, uint8_t* output,
                       int width, int height, float* elapsed_ms);

/**
 * @brief CPU Adaptive Thresholding (Otsu's method)
 */
void cpu_threshold(const uint8_t* input, uint8_t* output,
                   int width, int height, float* elapsed_ms);

#endif // CPU_REFERENCE_H
