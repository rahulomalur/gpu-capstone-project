/**
 * @file timer.h
 * @brief GPU and CPU timing utilities for benchmarking
 * 
 * Provides wrapper classes around CUDA events and std::chrono
 * for accurate performance measurement of GPU kernels and CPU operations.
 */

#ifndef TIMER_H
#define TIMER_H

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

/**
 * @class GpuTimer
 * @brief Measures elapsed time for GPU operations using CUDA events
 */
class GpuTimer {
public:
    GpuTimer() {
        cudaEventCreate(&start_);
        cudaEventCreate(&stop_);
    }

    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start() {
        cudaEventRecord(start_, 0);
    }

    void stop() {
        cudaEventRecord(stop_, 0);
        cudaEventSynchronize(stop_);
    }

    /**
     * @return Elapsed time in milliseconds
     */
    float elapsed_ms() {
        float elapsed = 0.0f;
        cudaEventElapsedTime(&elapsed, start_, stop_);
        return elapsed;
    }

private:
    cudaEvent_t start_, stop_;
};

/**
 * @class CpuTimer
 * @brief Measures elapsed time for CPU operations using std::chrono
 */
class CpuTimer {
public:
    void start() {
        start_ = std::chrono::high_resolution_clock::now();
    }

    void stop() {
        stop_ = std::chrono::high_resolution_clock::now();
    }

    /**
     * @return Elapsed time in milliseconds
     */
    float elapsed_ms() {
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop_ - start_);
        return duration.count() / 1000.0f;
    }

private:
    std::chrono::high_resolution_clock::time_point start_, stop_;
};

/**
 * @brief Macro to check CUDA API calls and report errors
 */
#define CUDA_CHECK(call)                                                      \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#endif // TIMER_H
