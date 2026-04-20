#!/bin/bash
################################################################################
# run.sh - Run the GPU-Accelerated Image Processing Pipeline
#
# This script performs the complete pipeline:
# 1. Downloads test images from the USC-SIPI database (if not already present)
# 2. Builds the CUDA application
# 3. Runs all image processing operations with benchmarking
################################################################################

set -e

echo "========================================================="
echo "  GPU-Accelerated Image Processing Pipeline"
echo "  CUDA at Scale for the Enterprise - Capstone Project"
echo "========================================================="
echo ""

# Step 1: Download images if input directory is empty
if [ -z "$(ls -A data/input/ 2>/dev/null)" ]; then
    echo "[Step 1/3] Downloading test images from USC-SIPI database..."
    bash scripts/download_images.sh
else
    echo "[Step 1/3] Input images already present. Skipping download."
    echo "  Found $(ls data/input/*.png 2>/dev/null | wc -l) images in data/input/"
fi

echo ""

# Step 2: Build the project
echo "[Step 2/3] Building CUDA application..."
make clean
make
echo ""

# Step 3: Run the pipeline
echo "[Step 3/3] Running image processing pipeline..."
echo ""
./bin/image_pipeline --input data/input --output data/output --all

echo ""
echo "========================================================="
echo "  Pipeline Complete!"
echo "  Results: data/output/results/benchmark.csv"
echo "  Log:     data/output/results/execution.log"
echo "  Images:  data/output/{histogram_eq,sobel_edge,gaussian_blur,threshold}/"
echo "========================================================="
