/**
 * @file main.cu
 * @brief Main driver for GPU-Accelerated Image Processing Pipeline
 * 
 * Entry point for the CUDA image processing pipeline. Processes images
 * from the USC-SIPI database through four GPU-accelerated operations:
 * 1. Histogram Equalization
 * 2. Sobel Edge Detection
 * 3. Gaussian Blur
 * 4. Adaptive Thresholding (Otsu)
 * 
 * Compares GPU performance against CPU reference implementations
 * and outputs benchmark results as CSV.
 * 
 * Usage:
 *   ./bin/image_pipeline --input <dir> --output <dir> [--op <operation>|--all]
 * 
 * @author Rahul
 * @date 2026
 */

// stb_image implementation (must be defined exactly once)
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <ctime>
#include <cuda_runtime.h>

#include "utils.h"
#include "timer.h"
#include "image_processing.h"
#include "cpu_reference.h"

// ============================================================================
// Configuration
// ============================================================================

struct Config {
    std::string input_dir;
    std::string output_dir;
    bool run_all;
    bool run_histogram;
    bool run_sobel;
    bool run_blur;
    bool run_threshold;
};

// ============================================================================
// Helper Functions
// ============================================================================

void print_usage(const char* prog_name) {
    printf("\n");
    printf("========================================================\n");
    printf("  GPU-Accelerated Image Processing Pipeline\n");
    printf("  Using CUDA & USC-SIPI Image Database\n");
    printf("========================================================\n\n");
    printf("Usage: %s [options]\n\n", prog_name);
    printf("Options:\n");
    printf("  --input  <dir>   Input directory with grayscale images\n");
    printf("  --output <dir>   Output directory for processed images\n");
    printf("  --all            Run all operations (default)\n");
    printf("  --op <name>      Run specific operation:\n");
    printf("                     histogram  - Histogram Equalization\n");
    printf("                     sobel      - Sobel Edge Detection\n");
    printf("                     blur       - Gaussian Blur\n");
    printf("                     threshold  - Otsu Thresholding\n");
    printf("  --help           Show this help message\n\n");
    printf("Example:\n");
    printf("  %s --input data/input --output data/output --all\n\n", prog_name);
}

void print_gpu_info() {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    
    if (device_count == 0) {
        printf("WARNING: No CUDA-capable GPU detected!\n");
        return;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("\n--- GPU Information ---\n");
    printf("  Device:          %s\n", prop.name);
    printf("  Compute:         %d.%d\n", prop.major, prop.minor);
    printf("  Global Memory:   %.1f MB\n", prop.totalGlobalMem / (1024.0f * 1024.0f));
    printf("  Shared Memory:   %.1f KB/block\n", prop.sharedMemPerBlock / 1024.0f);
    printf("  Max Threads:     %d/block\n", prop.maxThreadsPerBlock);
    printf("  Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("----------------------\n\n");
}

Config parse_args(int argc, char* argv[]) {
    Config config;
    config.input_dir = "data/input";
    config.output_dir = "data/output";
    config.run_all = true;
    config.run_histogram = false;
    config.run_sobel = false;
    config.run_blur = false;
    config.run_threshold = false;
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            exit(0);
        } else if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
            config.input_dir = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            config.output_dir = argv[++i];
        } else if (strcmp(argv[i], "--all") == 0) {
            config.run_all = true;
        } else if (strcmp(argv[i], "--op") == 0 && i + 1 < argc) {
            config.run_all = false;
            std::string op = argv[++i];
            if (op == "histogram") config.run_histogram = true;
            else if (op == "sobel") config.run_sobel = true;
            else if (op == "blur") config.run_blur = true;
            else if (op == "threshold") config.run_threshold = true;
            else {
                fprintf(stderr, "ERROR: Unknown operation '%s'\n", op.c_str());
                exit(1);
            }
        }
    }
    
    return config;
}

// ============================================================================
// Benchmark Result
// ============================================================================

struct BenchmarkResult {
    std::string image_name;
    std::string operation;
    int width;
    int height;
    float cpu_ms;
    float gpu_ms;
    float speedup;
};

// ============================================================================
// Process Single Image
// ============================================================================

void process_image(const std::string& image_path, const Config& config,
                   std::vector<BenchmarkResult>& results, FILE* log_file) {
    int width, height;
    uint8_t* h_input = load_grayscale_image(image_path.c_str(), &width, &height);
    if (!h_input) return;
    
    std::string basename = get_basename(image_path);
    int image_size = width * height;
    
    fprintf(log_file, "[%s] Processing: %s (%dx%d)\n", __TIME__, basename.c_str(), width, height);
    
    // Allocate device memory
    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, image_size));
    CUDA_CHECK(cudaMalloc(&d_output, image_size));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, image_size, cudaMemcpyHostToDevice));
    
    // Allocate host output buffer
    uint8_t* h_output = (uint8_t*)malloc(image_size);
    uint8_t* h_cpu_output = (uint8_t*)malloc(image_size);
    
    // Lambda to run one operation
    auto run_operation = [&](const char* op_name,
                             void (*gpu_func)(const uint8_t*, uint8_t*, int, int, float*),
                             void (*cpu_func)(const uint8_t*, uint8_t*, int, int, float*),
                             const char* output_subdir) {
        printf("\n  [GPU] %s on %s...\n", op_name, basename.c_str());
        
        float gpu_ms = 0, cpu_ms = 0;
        
        // GPU execution
        CUDA_CHECK(cudaMemset(d_output, 0, image_size));
        gpu_func(d_input, d_output, width, height, &gpu_ms);
        CUDA_CHECK(cudaMemcpy(h_output, d_output, image_size, cudaMemcpyDeviceToHost));
        
        // Save GPU output
        std::string gpu_out_dir = config.output_dir + "/" + output_subdir;
        ensure_directory(gpu_out_dir.c_str());
        std::string gpu_out_path = gpu_out_dir + "/" + basename + ".png";
        save_grayscale_image(gpu_out_path.c_str(), h_output, width, height);
        
        // CPU execution
        printf("  [CPU] %s on %s...\n", op_name, basename.c_str());
        cpu_func(h_input, h_cpu_output, width, height, &cpu_ms);
        
        float speedup = (gpu_ms > 0) ? cpu_ms / gpu_ms : 0;
        
        printf("  Results: CPU=%.3f ms, GPU=%.3f ms, Speedup=%.1fx\n", 
               cpu_ms, gpu_ms, speedup);
        
        fprintf(log_file, "  %s: CPU=%.3f ms, GPU=%.3f ms, Speedup=%.1fx\n",
                op_name, cpu_ms, gpu_ms, speedup);
        
        BenchmarkResult result;
        result.image_name = basename;
        result.operation = op_name;
        result.width = width;
        result.height = height;
        result.cpu_ms = cpu_ms;
        result.gpu_ms = gpu_ms;
        result.speedup = speedup;
        results.push_back(result);
    };
    
    // Run requested operations
    if (config.run_all || config.run_histogram) {
        run_operation("Histogram_Equalization", gpu_histogram_equalize, 
                     cpu_histogram_equalize, "histogram_eq");
    }
    
    if (config.run_all || config.run_sobel) {
        run_operation("Sobel_Edge_Detection", gpu_sobel_edge,
                     cpu_sobel_edge, "sobel_edge");
    }
    
    if (config.run_all || config.run_blur) {
        run_operation("Gaussian_Blur", gpu_gaussian_blur,
                     cpu_gaussian_blur, "gaussian_blur");
    }
    
    if (config.run_all || config.run_threshold) {
        run_operation("Otsu_Thresholding", gpu_threshold,
                     cpu_threshold, "threshold");
    }
    
    // Cleanup
    free(h_output);
    free(h_cpu_output);
    stbi_image_free(h_input);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    // Parse command-line arguments
    Config config = parse_args(argc, argv);
    
    printf("\n");
    printf("========================================================\n");
    printf("  GPU-Accelerated Image Processing Pipeline\n");
    printf("  CUDA at Scale for the Enterprise - Capstone Project\n");
    printf("  Data Source: USC-SIPI Image Database\n");
    printf("========================================================\n");
    
    // Print GPU info
    print_gpu_info();
    
    // List input images
    std::vector<std::string> images = list_images(config.input_dir.c_str());
    
    if (images.empty()) {
        fprintf(stderr, "ERROR: No images found in %s\n", config.input_dir.c_str());
        fprintf(stderr, "Please run: bash scripts/download_images.sh\n");
        return 1;
    }
    
    printf("Found %zu images in %s\n", images.size(), config.input_dir.c_str());
    for (const auto& img : images) {
        printf("  - %s\n", img.c_str());
    }
    
    // Create output directories
    ensure_directory(config.output_dir.c_str());
    std::string results_dir = config.output_dir + "/results";
    ensure_directory(results_dir.c_str());
    
    // Open log file
    std::string log_path = results_dir + "/execution.log";
    FILE* log_file = fopen(log_path.c_str(), "w");
    if (!log_file) {
        fprintf(stderr, "ERROR: Cannot open log file: %s\n", log_path.c_str());
        return 1;
    }
    
    // Write log header
    time_t now = time(nullptr);
    fprintf(log_file, "=== GPU Image Processing Pipeline - Execution Log ===\n");
    fprintf(log_file, "Timestamp: %s", ctime(&now));
    fprintf(log_file, "Input Directory: %s\n", config.input_dir.c_str());
    fprintf(log_file, "Output Directory: %s\n", config.output_dir.c_str());
    fprintf(log_file, "Number of Images: %zu\n\n", images.size());
    
    // Process all images
    std::vector<BenchmarkResult> results;
    
    for (const auto& image_path : images) {
        printf("\n--------------------------------------------------------\n");
        process_image(image_path, config, results, log_file);
    }
    
    // Write CSV results
    std::string csv_path = results_dir + "/benchmark.csv";
    FILE* csv_file = fopen(csv_path.c_str(), "w");
    if (csv_file) {
        fprintf(csv_file, "image,operation,width,height,cpu_ms,gpu_ms,speedup\n");
        for (const auto& r : results) {
            fprintf(csv_file, "%s,%s,%d,%d,%.3f,%.3f,%.1f\n",
                    r.image_name.c_str(), r.operation.c_str(),
                    r.width, r.height, r.cpu_ms, r.gpu_ms, r.speedup);
        }
        fclose(csv_file);
        printf("\nBenchmark CSV saved: %s\n", csv_path.c_str());
    }
    
    // Print summary table
    printf("\n========================================================\n");
    printf("  BENCHMARK SUMMARY\n");
    printf("========================================================\n");
    printf("%-15s %-25s %6s %6s %8s %8s %8s\n",
           "Image", "Operation", "Width", "Height", "CPU(ms)", "GPU(ms)", "Speedup");
    printf("------------------------------------------------------------------------\n");
    
    float total_cpu = 0, total_gpu = 0;
    for (const auto& r : results) {
        printf("%-15s %-25s %6d %6d %8.3f %8.3f %7.1fx\n",
               r.image_name.c_str(), r.operation.c_str(),
               r.width, r.height, r.cpu_ms, r.gpu_ms, r.speedup);
        total_cpu += r.cpu_ms;
        total_gpu += r.gpu_ms;
    }
    printf("------------------------------------------------------------------------\n");
    printf("%-42s %8.3f %8.3f %7.1fx\n", "TOTAL", total_cpu, total_gpu,
           (total_gpu > 0) ? total_cpu / total_gpu : 0);
    printf("========================================================\n");
    
    // Finalize log
    fprintf(log_file, "\n=== Summary ===\n");
    fprintf(log_file, "Total operations: %zu\n", results.size());
    fprintf(log_file, "Total CPU time: %.3f ms\n", total_cpu);
    fprintf(log_file, "Total GPU time: %.3f ms\n", total_gpu);
    fprintf(log_file, "Overall speedup: %.1fx\n", (total_gpu > 0) ? total_cpu / total_gpu : 0);
    fclose(log_file);
    
    printf("\nExecution log saved: %s\n", log_path.c_str());
    printf("All output images saved to: %s\n\n", config.output_dir.c_str());
    
    return 0;
}
