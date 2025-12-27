/**
 * @file cifar10.h
 * @brief CIFAR-10 dataset loader declarations for Phase 4
 */

#ifndef CIFAR10_H
#define CIFAR10_H

#include <vector>
#include <string>

class CIFAR10Loader {
public:
    std::vector<std::vector<float>> train_images;
    std::vector<int> train_labels;
    std::vector<std::vector<float>> test_images;
    std::vector<int> test_labels;

    // Class names for CIFAR-10
    const std::vector<std::string> class_names = {
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    };

    bool load(const std::string& path);
    void printInfo() const;

private:
    bool loadBatch(const std::string& filename,
                   std::vector<std::vector<float>>& images,
                   std::vector<int>& labels);
};

#endif // CIFAR10_H
