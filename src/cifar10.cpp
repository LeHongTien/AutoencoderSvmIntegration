/**
 * @file cifar10.cpp
 * @brief CIFAR-10 dataset loader implementation for Phase 4
 */

#include "cifar10.h"
#include <iostream>
#include <fstream>
#include <iomanip>

bool CIFAR10Loader::loadBatch(const std::string& filename,
                               std::vector<std::vector<float>>& images,
                               std::vector<int>& labels) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open " << filename << std::endl;
        return false;
    }

    const int image_size = 32 * 32 * 3;
    std::vector<unsigned char> buffer(1 + image_size);

    while (file.read(reinterpret_cast<char*>(buffer.data()), 1 + image_size)) {
        labels.push_back(buffer[0]);

        std::vector<float> image(image_size);
        
        // Convert CHW -> HWC and normalize to [0,1]
        for (int h = 0; h < 32; h++) {
            for (int w = 0; w < 32; w++) {
                for (int c = 0; c < 3; c++) {
                    int chw_idx = c * 32 * 32 + h * 32 + w;
                    int hwc_idx = h * 32 * 3 + w * 3 + c;
                    image[hwc_idx] = buffer[1 + chw_idx] / 255.0f;
                }
            }
        }
        images.push_back(image);
    }

    return true;
}

bool CIFAR10Loader::load(const std::string& path) {
    std::cout << "\n========== LOADING CIFAR-10 DATASET ==========\n";
    std::cout << "Path: " << path << std::endl;

    // Load training data (5 batches)
    for (int i = 1; i <= 5; i++) {
        std::string filename = path + "/data_batch_" + std::to_string(i) + ".bin";
        std::cout << "  Loading " << filename << "..." << std::flush;
        if (!loadBatch(filename, train_images, train_labels)) {
            return false;
        }
        std::cout << " ✓" << std::endl;
    }

    // Load test data
    std::string test_filename = path + "/test_batch.bin";
    std::cout << "  Loading " << test_filename << "..." << std::flush;
    if (!loadBatch(test_filename, test_images, test_labels)) {
        return false;
    }
    std::cout << " ✓" << std::endl;

    printInfo();
    return true;
}

void CIFAR10Loader::printInfo() const {
    std::cout << "\n📊 Dataset loaded:\n";
    std::cout << "   Training images: " << train_images.size() << std::endl;
    std::cout << "   Test images: " << test_images.size() << std::endl;
    std::cout << "   Image size: 32x32x3 (HWC format)" << std::endl;
    std::cout << "   Classes: " << class_names.size() << " (";
    for (size_t i = 0; i < class_names.size(); i++) {
        std::cout << class_names[i];
        if (i < class_names.size() - 1) std::cout << ", ";
    }
    std::cout << ")\n";
}
