/**
 * @file image_processing.h
 * @brief GPU-accelerated image processing operations using CUDA
 * 
 * Declares four core image processing functions that run on the GPU:
 * 1. Histogram Equalization
 * 2. Sobel Edge Detection
 * 3. Gaussian Blur (separable)
 * 4. Adaptive Thresholding (Otsu's method)
 * 
 * Each function operates on grayscale (8-bit) images and returns
 * the elapsed GPU time in milliseconds.
 */

#ifndef IMAGE_PROCESSING_H
#define IMAGE_PROCESSING_H

#include <cstdint>

/**
 * @brief GPU Histogram Equalization
 * 
 * Computes a 256-bin histogram using shared memory atomics,
 * builds the CDF via prefix sum, then remaps pixel intensities
 * to equalize the histogram distribution.
 * 
 * @param d_input    Device pointer to input image (grayscale, 8-bit)
 * @param d_output   Device pointer to output image (grayscale, 8-bit)
 * @param width      Image width in pixels
 * @param height     Image height in pixels
 * @param elapsed_ms Output: GPU execution time in milliseconds
 */
void gpu_histogram_equalize(const uint8_t* d_input, uint8_t* d_output,
                            int width, int height, float* elapsed_ms);

/**
 * @brief GPU Sobel Edge Detection
 * 
 * Applies 3x3 Sobel operators (Gx and Gy) using shared memory tiling,
 * computes gradient magnitude as sqrt(Gx^2 + Gy^2), and clamps to [0, 255].
 * 
 * @param d_input    Device pointer to input image (grayscale, 8-bit)
 * @param d_output   Device pointer to output image (grayscale, 8-bit)
 * @param width      Image width in pixels
 * @param height     Image height in pixels
 * @param elapsed_ms Output: GPU execution time in milliseconds
 */
void gpu_sobel_edge(const uint8_t* d_input, uint8_t* d_output,
                    int width, int height, float* elapsed_ms);

/**
 * @brief GPU Gaussian Blur (Separable 5x5)
 * 
 * Performs Gaussian blur using two separable 1D passes (horizontal then vertical)
 * with shared memory tiling and halo regions for efficient memory access.
 * Uses sigma = 1.0 by default.
 * 
 * @param d_input    Device pointer to input image (grayscale, 8-bit)
 * @param d_output   Device pointer to output image (grayscale, 8-bit)
 * @param width      Image width in pixels
 * @param height     Image height in pixels
 * @param elapsed_ms Output: GPU execution time in milliseconds
 */
void gpu_gaussian_blur(const uint8_t* d_input, uint8_t* d_output,
                       int width, int height, float* elapsed_ms);

/**
 * @brief GPU Adaptive Thresholding using Otsu's Method
 * 
 * Computes the optimal threshold via GPU histogram and Otsu's
 * inter-class variance maximization, then applies binary thresholding.
 * 
 * @param d_input    Device pointer to input image (grayscale, 8-bit)
 * @param d_output   Device pointer to output image (grayscale, 8-bit)
 * @param width      Image width in pixels
 * @param height     Image height in pixels
 * @param elapsed_ms Output: GPU execution time in milliseconds
 */
void gpu_threshold(const uint8_t* d_input, uint8_t* d_output,
                   int width, int height, float* elapsed_ms);

#endif // IMAGE_PROCESSING_H
