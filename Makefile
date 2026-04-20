################################################################################
# Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
################################################################################
#
# GPU-Accelerated Image Processing Pipeline
# Makefile (supported on Linux)
#
################################################################################

# Compiler configuration
CUDA_PATH  ?= /usr/local/cuda-13.2
NVCC        = $(CUDA_PATH)/bin/nvcc
CXX         = g++

# Compiler flags
# RTX 3060 = Compute Capability 8.6 (Ampere)
CXXFLAGS    = -std=c++11 -O2 -Ilib -Isrc
NVCCFLAGS   = -std=c++11 -O2 -Ilib -Isrc -gencode arch=compute_86,code=sm_86

# Linker flags
LDFLAGS     = -L$(CUDA_PATH)/lib64 -lcudart

# Directories
SRC_DIR     = src
BIN_DIR     = bin
DATA_DIR    = data
LIB_DIR     = lib

# Source files
CU_SRCS     = $(SRC_DIR)/main.cu $(SRC_DIR)/image_processing.cu
CPP_SRCS    = $(SRC_DIR)/cpu_reference.cpp

# Target
TARGET      = $(BIN_DIR)/image_pipeline

# Default rule
all: $(TARGET)

# Build the executable
$(TARGET): $(CU_SRCS) $(CPP_SRCS)
	@mkdir -p $(BIN_DIR)
	@echo "Building GPU Image Processing Pipeline..."
	$(NVCC) $(NVCCFLAGS) $(CU_SRCS) $(CPP_SRCS) -o $(TARGET) $(LDFLAGS)
	@echo "Build complete: $(TARGET)"

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(BIN_DIR)/*
	@echo "Clean complete."

# Download input data
data:
	@echo "Downloading SIPI test images..."
	bash scripts/download_images.sh

# Run the pipeline
run: $(TARGET)
	./$(TARGET) --input $(DATA_DIR)/input --output $(DATA_DIR)/output --all

# Help
help:
	@echo ""
	@echo "GPU-Accelerated Image Processing Pipeline"
	@echo "==========================================="
	@echo ""
	@echo "Available make commands:"
	@echo "  make          - Build the project"
	@echo "  make clean    - Clean build artifacts"
	@echo "  make data     - Download SIPI test images"
	@echo "  make run      - Build and run the pipeline"
	@echo "  make help     - Display this help message"
	@echo ""

.PHONY: all clean data run help
