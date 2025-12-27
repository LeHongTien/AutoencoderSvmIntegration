# Makefile for Phase 4: SVM Integration
# Builds feature extractor using autoencoder encoder

# Compiler settings
NVCC = nvcc
CXX = g++
CUDA_PATH ?= /usr/local/cuda

# Flags
NVCC_FLAGS = -O3 -std=c++17 -Xcompiler -Wall
CUDA_ARCH = -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_86,code=sm_86

# For Google Colab (Tesla T4)
COLAB_ARCH = -gencode arch=compute_75,code=sm_75

# Directories
SRC_DIR = src
INCLUDE_DIR = include
BUILD_DIR = build
OUTPUT_DIR = output

# Source files
MAIN_SRC = $(SRC_DIR)/main.cu
CPP_SRCS = $(SRC_DIR)/cifar10.cpp

# Target
TARGET = svm_integration

# Default build for local machine
all: dirs $(TARGET)
	@echo ""
	@echo "✅ Build complete!"
	@echo "   Executable: ./$(TARGET)"
	@echo ""
	@echo "Usage:"
	@echo "   ./$(TARGET) extract <cifar_path> <weights_path> <output_dir>"
	@echo ""

# Build for Google Colab
colab: CUDA_ARCH = $(COLAB_ARCH)
colab: dirs $(TARGET)
	@echo ""
	@echo "✅ Colab build complete!"
	@echo ""

# Create directories
dirs:
	@mkdir -p $(BUILD_DIR)
	@mkdir -p $(OUTPUT_DIR)

# Main target
$(TARGET): $(MAIN_SRC) $(CPP_SRCS)
	$(NVCC) $(NVCC_FLAGS) $(CUDA_ARCH) -I$(INCLUDE_DIR) -I$(SRC_DIR) -o $@ $(MAIN_SRC) $(CPP_SRCS) -x cu

# Clean
clean:
	rm -rf $(BUILD_DIR) $(TARGET)
	@echo "Cleaned build files"

# Clean all including output
cleanall: clean
	rm -rf $(OUTPUT_DIR)
	@echo "Cleaned all files including output"

# Run feature extraction
extract: $(TARGET)
	./$(TARGET) extract ./data/cifar-10-batches-bin ./weights/autoencoder_best.bin ./$(OUTPUT_DIR)

# Help
help:
	@echo ""
	@echo "Phase 4: SVM Integration - Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  make          - Build for local machine"
	@echo "  make colab    - Build for Google Colab (Tesla T4)"
	@echo "  make clean    - Remove build files"
	@echo "  make cleanall - Remove all generated files"
	@echo "  make extract  - Run feature extraction"
	@echo "  make help     - Show this help"
	@echo ""

.PHONY: all colab dirs clean cleanall extract help
