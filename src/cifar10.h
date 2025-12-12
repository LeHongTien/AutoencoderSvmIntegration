/**
 * @file cifar10.h
 * @brief CIFAR-10 dataset loader
 * 
 * Loads CIFAR-10 binary format (batches.meta.txt, data_batch_*.bin, test_batch.bin)
 */

#ifndef CIFAR10_H
#define CIFAR10_H

#include "common.h"
#include <fstream>

class CIFAR10Loader {
public:
    std::vector<std::vector<float>> train_images;
    std::vector<int> train_labels;
    std::vector<std::vector<float>> test_images;
    std::vector<int> test_labels;
    
    bool load(const std::string& data_path) {
        std::cout << "\n========== LOADING CIFAR-10 ==========\n";
        std::cout << "Path: " << data_path << std::endl;
        
        Timer timer("CIFAR-10");
        
        // Load training data (5 batches)
        for (int i = 1; i <= 5; ++i) {
            std::string filename = data_path + "/data_batch_" + std::to_string(i) + ".bin";
            if (!loadBatch(filename, train_images, train_labels)) {
                std::cerr << "Failed to load: " << filename << std::endl;
                return false;
            }
            std::cout << "  Loaded batch " << i << " (" << train_images.size() << " images)\n";
        }
        
        // Load test data
        std::string test_file = data_path + "/test_batch.bin";
        if (!loadBatch(test_file, test_images, test_labels)) {
            std::cerr << "Failed to load: " << test_file << std::endl;
            return false;
        }
        
        std::cout << "\n  Training: " << train_images.size() << " images\n";
        std::cout << "  Testing:  " << test_images.size() << " images\n";
        timer.report("Load time");
        std::cout << "=======================================\n\n";
        
        return true;
    }
    
private:
    bool loadBatch(const std::string& filename, 
                   std::vector<std::vector<float>>& images,
                   std::vector<int>& labels) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            return false;
        }
        
        const int num_images = 10000;
        const int image_size = 32 * 32 * 3;
        
        for (int i = 0; i < num_images; ++i) {
            // Read label (1 byte)
            unsigned char label;
            file.read(reinterpret_cast<char*>(&label), 1);
            labels.push_back(static_cast<int>(label));
            
            // Read image (3072 bytes: 3 channels x 32 x 32) in CHW format
            std::vector<unsigned char> raw_image(image_size);
            file.read(reinterpret_cast<char*>(raw_image.data()), image_size);
            
            // Convert to float [0, 1] and rearrange CHW -> HWC format
            // This matches Phase 3's format
            std::vector<float> image(image_size);
            for (int h = 0; h < 32; ++h) {
                for (int w = 0; w < 32; ++w) {
                    for (int c = 0; c < 3; ++c) {
                        // CHW: src[c * 32 * 32 + h * 32 + w]
                        // HWC: dst[h * 32 * 3 + w * 3 + c]
                        int src_idx = c * 32 * 32 + h * 32 + w;
                        int dst_idx = h * 32 * 3 + w * 3 + c;
                        image[dst_idx] = static_cast<float>(raw_image[src_idx]) / 255.0f;
                    }
                }
            }
            images.push_back(image);
        }
        
        return true;
    }
};

#endif // CIFAR10_H
