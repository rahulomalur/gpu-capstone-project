/**
 * @file utils.h
 * @brief Image I/O utilities using stb_image libraries
 * 
 * Provides helper functions to load and save grayscale images.
 * Uses stb_image.h for loading and stb_image_write.h for saving.
 */

#ifndef UTILS_H
#define UTILS_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <sys/stat.h>

// stb_image implementation is in main.cu
#include "stb_image.h"
#include "stb_image_write.h"

/**
 * @brief Load a grayscale image from disk
 * @param path      Path to the image file (PNG, JPG, BMP, TIF)
 * @param width     Output: image width in pixels
 * @param height    Output: image height in pixels
 * @return          Pointer to pixel data (caller must free with stbi_image_free)
 */
inline uint8_t* load_grayscale_image(const char* path, int* width, int* height) {
    int channels;
    // Force loading as single-channel grayscale
    uint8_t* data = stbi_load(path, width, height, &channels, 1);
    if (!data) {
        fprintf(stderr, "ERROR: Failed to load image: %s\n", path);
        fprintf(stderr, "  stb_image error: %s\n", stbi_failure_reason());
        return nullptr;
    }
    printf("  Loaded: %s (%dx%d, original channels: %d)\n", path, *width, *height, channels);
    return data;
}

/**
 * @brief Save a grayscale image to disk as PNG
 * @param path      Output file path
 * @param data      Pointer to pixel data
 * @param width     Image width in pixels
 * @param height    Image height in pixels
 * @return          true on success
 */
inline bool save_grayscale_image(const char* path, const uint8_t* data, int width, int height) {
    int result = stbi_write_png(path, width, height, 1, data, width);
    if (!result) {
        fprintf(stderr, "ERROR: Failed to save image: %s\n", path);
        return false;
    }
    printf("  Saved: %s (%dx%d)\n", path, width, height);
    return true;
}

/**
 * @brief List all image files in a directory
 * @param dir_path  Path to directory
 * @return          Vector of full file paths
 */
inline std::vector<std::string> list_images(const char* dir_path) {
    std::vector<std::string> files;
    DIR* dir = opendir(dir_path);
    if (!dir) {
        fprintf(stderr, "ERROR: Cannot open directory: %s\n", dir_path);
        return files;
    }
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        // Check for common image extensions
        if (name.size() > 4) {
            std::string ext = name.substr(name.size() - 4);
            // Convert to lowercase for comparison
            for (auto& c : ext) c = tolower(c);
            if (ext == ".png" || ext == ".jpg" || ext == ".bmp" || ext == ".tif") {
                std::string full_path = std::string(dir_path) + "/" + name;
                files.push_back(full_path);
            }
        }
        // Also check .jpeg and .tiff
        if (name.size() > 5) {
            std::string ext = name.substr(name.size() - 5);
            for (auto& c : ext) c = tolower(c);
            if (ext == ".jpeg" || ext == ".tiff") {
                std::string full_path = std::string(dir_path) + "/" + name;
                files.push_back(full_path);
            }
        }
    }
    closedir(dir);
    
    // Sort for deterministic order
    std::sort(files.begin(), files.end());
    return files;
}

/**
 * @brief Extract filename without path and extension
 */
inline std::string get_basename(const std::string& path) {
    size_t last_slash = path.find_last_of("/\\");
    std::string filename = (last_slash == std::string::npos) ? path : path.substr(last_slash + 1);
    size_t last_dot = filename.find_last_of('.');
    if (last_dot != std::string::npos) {
        filename = filename.substr(0, last_dot);
    }
    return filename;
}

/**
 * @brief Ensure a directory exists, create if necessary
 */
inline void ensure_directory(const char* path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        // Directory doesn't exist, create it
        std::string cmd = "mkdir -p " + std::string(path);
        system(cmd.c_str());
    }
}

#endif // UTILS_H
