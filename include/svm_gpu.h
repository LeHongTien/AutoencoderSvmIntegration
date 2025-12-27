/**
 * @file svm_gpu.h
 * @brief GPU-accelerated SVM declarations using CUDA
 * 
 * Phase 4: SVM Integration
 * 
 * Implementation uses custom CUDA kernels for:
 * 1. RBF Kernel Matrix computation (parallelized)
 * 2. SVM prediction using precomputed alpha values
 */

#ifndef SVM_GPU_H
#define SVM_GPU_H

#include "common.h"
#include <vector>
#include <string>

// ============================================================================
// CUDA KERNELS FOR SVM
// ============================================================================

/**
 * Compute RBF Kernel: K(x,y) = exp(-gamma * ||x-y||^2)
 */
__global__ void rbfKernelMatrixKernel(
    const float* X,
    const float* Y,
    float* K,
    int n_samples,
    int m_samples,
    int n_features,
    float gamma
);

/**
 * SVM Prediction kernel
 */
__global__ void svmPredictKernel(
    const float* K,
    const float* alpha_y,
    float* decisions,
    int n_test,
    int n_sv,
    float b
);

// ============================================================================
// SVM CLASS WITH GPU ACCELERATION
// ============================================================================

class SVMClassifierGPU {
private:
    // Model parameters
    std::vector<std::vector<float>> support_vectors;
    std::vector<float> alpha;
    std::vector<int> sv_labels;
    float bias;
    float gamma;
    
    // GPU memory
    float* d_support_vectors = nullptr;
    float* d_alpha_y = nullptr;
    int n_sv = 0;
    int n_features = 0;
    
    // Multi-class (one-vs-one)
    int n_classes;
    std::vector<std::pair<int, int>> class_pairs;
    std::vector<float> all_biases;
    std::vector<std::vector<float>> all_alpha_y;
    
public:
    SVMClassifierGPU(float gamma_val = 0.001f);
    ~SVMClassifierGPU();
    
    void freeGPU();
    
    // Save features to libsvm format for training with ThunderSVM
    static void saveLibSVMFormat(
        const std::string& filename,
        const std::vector<std::vector<float>>& features,
        const std::vector<int>& labels
    );
    
    // Save features to binary format for cuML training
    static void saveBinaryFormat(
        const std::string& filename,
        const std::vector<std::vector<float>>& features,
        const std::vector<int>& labels
    );
    
    // Save labels separately
    static void saveLabels(
        const std::string& filename,
        const std::vector<int>& labels
    );
    
    // Load ThunderSVM model file
    bool loadModel(const std::string& filename);
    
    // Allocate GPU memory for prediction
    void allocateGPU();
    
    // Predict using GPU acceleration
    std::vector<int> predict(const std::vector<std::vector<float>>& features);
    
    // Calculate accuracy
    static float accuracy(const std::vector<int>& predictions, const std::vector<int>& labels);
    
    // Save predictions to file
    static void savePredictions(const std::string& filename, 
                                const std::vector<int>& predictions,
                                const std::vector<int>& labels);
};

#endif // SVM_GPU_H
