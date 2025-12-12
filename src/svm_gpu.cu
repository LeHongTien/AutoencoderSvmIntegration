/**
 * @file svm_gpu.cu
 * @brief GPU-accelerated SVM using CUDA
 * 
 * Phase 4: SVM Integration
 * 
 * Implementation uses custom CUDA kernels for:
 * 1. RBF Kernel Matrix computation (parallelized)
 * 2. SVM prediction using precomputed alpha values
 * 
 * For training, we use libsvm format and ThunderSVM library
 * (more stable and optimized than custom implementation)
 */

#ifndef SVM_GPU_CU
#define SVM_GPU_CU

#include "common.h"
#include <cuda_runtime.h>
#include <cmath>
#include <fstream>

// ============================================================================
// CUDA KERNELS FOR SVM
// ============================================================================

/**
 * Compute RBF Kernel: K(x,y) = exp(-gamma * ||x-y||^2)
 * 
 * Each thread computes one kernel value K[i,j]
 */
__global__ void rbfKernelMatrixKernel(
    const float* X,      // [n_samples, n_features]
    const float* Y,      // [m_samples, n_features]
    float* K,            // [n_samples, m_samples] output
    int n_samples,
    int m_samples,
    int n_features,
    float gamma
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < n_samples && j < m_samples) {
        float dist_sq = 0.0f;
        for (int f = 0; f < n_features; f++) {
            float diff = X[i * n_features + f] - Y[j * n_features + f];
            dist_sq += diff * diff;
        }
        K[i * m_samples + j] = expf(-gamma * dist_sq);
    }
}

/**
 * SVM Prediction kernel
 * 
 * decision(x) = sum_i (alpha_i * y_i * K(x_i, x)) + b
 */
__global__ void svmPredictKernel(
    const float* K,           // Kernel matrix [n_test, n_sv]
    const float* alpha_y,     // alpha[i] * y[i] for each support vector
    float* decisions,         // Output decision values [n_test]
    int n_test,
    int n_sv,
    float b
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n_test) {
        float decision = b;
        for (int j = 0; j < n_sv; j++) {
            decision += alpha_y[j] * K[i * n_sv + j];
        }
        decisions[i] = decision;
    }
}

// ============================================================================
// SVM CLASS WITH GPU ACCELERATION
// ============================================================================

class SVMClassifierGPU {
private:
    // Model parameters (loaded from file or trained)
    std::vector<std::vector<float>> support_vectors;  // [n_sv, n_features]
    std::vector<float> alpha;                         // Lagrange multipliers
    std::vector<int> sv_labels;                       // Labels of support vectors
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
    SVMClassifierGPU(float gamma_val = 0.001f) : gamma(gamma_val), bias(0), n_classes(10) {
        std::cout << "🎯 SVM Classifier GPU initialized\n";
        std::cout << "   Gamma: " << gamma << "\n";
    }
    
    ~SVMClassifierGPU() {
        freeGPU();
    }
    
    void freeGPU() {
        if (d_support_vectors) { cudaFree(d_support_vectors); d_support_vectors = nullptr; }
        if (d_alpha_y) { cudaFree(d_alpha_y); d_alpha_y = nullptr; }
    }
    
    /**
     * Save features to libsvm format for training with ThunderSVM
     */
    static void saveLibSVMFormat(
        const std::string& filename,
        const std::vector<std::vector<float>>& features,
        const std::vector<int>& labels
    ) {
        std::cout << "Saving features to libsvm format: " << filename << std::endl;
        
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create file!" << std::endl;
            return;
        }
        
        ProgressBar progress(features.size());
        
        for (size_t i = 0; i < features.size(); i++) {
            file << labels[i];
            
            for (size_t j = 0; j < features[i].size(); j++) {
                if (std::abs(features[i][j]) > 1e-8) {  // Skip zeros
                    file << " " << (j + 1) << ":" << features[i][j];
                }
            }
            file << "\n";
            
            if ((i + 1) % 1000 == 0) {
                progress.update(1000);
            }
        }
        
        progress.finish();
        std::cout << "  Saved " << features.size() << " samples\n";
    }
    
    /**
     * Save features to binary format for cuML training
     * Format: [n_samples (int32), n_features (int32), features (float32), labels (int32)]
     */
    static void saveBinaryFormat(
        const std::string& filename,
        const std::vector<std::vector<float>>& features,
        const std::vector<int>& labels
    ) {
        std::cout << "Saving features to binary format: " << filename << std::endl;
        
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create file!" << std::endl;
            return;
        }
        
        int n_samples = features.size();
        int n_features = features.empty() ? 0 : features[0].size();
        
        // Write header
        file.write(reinterpret_cast<const char*>(&n_samples), sizeof(int));
        file.write(reinterpret_cast<const char*>(&n_features), sizeof(int));
        
        // Write features (row-major)
        ProgressBar progress(n_samples);
        for (int i = 0; i < n_samples; i++) {
            file.write(reinterpret_cast<const char*>(features[i].data()), 
                      n_features * sizeof(float));
            if ((i + 1) % 5000 == 0) {
                progress.update(5000);
            }
        }
        progress.finish();
        
        // Write labels
        file.write(reinterpret_cast<const char*>(labels.data()), n_samples * sizeof(int));
        
        std::cout << "  Saved " << n_samples << " samples x " << n_features << " features\n";
        
        // Print file size
        file.seekp(0, std::ios::end);
        size_t file_size = file.tellp();
        std::cout << "  File size: " << (file_size / 1024.0 / 1024.0) << " MB\n";
    }
    
    /**
     * Save labels separately (for visualization)
     */
    static void saveLabels(
        const std::string& filename,
        const std::vector<int>& labels
    ) {
        std::ofstream file(filename);
        for (int label : labels) {
            file << label << "\n";
        }
        std::cout << "Labels saved to: " << filename << std::endl;
    }
    
    /**
     * Load ThunderSVM model file
     */
    bool loadModel(const std::string& filename) {
        std::cout << "Loading SVM model from: " << filename << std::endl;
        
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open model file!" << std::endl;
            return false;
        }
        
        std::string line;
        support_vectors.clear();
        alpha.clear();
        sv_labels.clear();
        
        // Parse ThunderSVM model format
        while (std::getline(file, line)) {
            if (line.find("gamma") != std::string::npos) {
                sscanf(line.c_str(), "gamma %f", &gamma);
            }
            else if (line.find("rho") != std::string::npos) {
                sscanf(line.c_str(), "rho %f", &bias);
                bias = -bias;  // ThunderSVM uses negative rho
            }
            else if (line.find("SV") != std::string::npos) {
                // Start reading support vectors
                while (std::getline(file, line) && !line.empty()) {
                    std::istringstream iss(line);
                    float alpha_val;
                    iss >> alpha_val;
                    alpha.push_back(alpha_val);
                    
                    std::vector<float> sv(FEATURE_DIM, 0.0f);
                    std::string token;
                    while (iss >> token) {
                        size_t colon = token.find(':');
                        if (colon != std::string::npos) {
                            int idx = std::stoi(token.substr(0, colon)) - 1;
                            float val = std::stof(token.substr(colon + 1));
                            if (idx < FEATURE_DIM) sv[idx] = val;
                        }
                    }
                    support_vectors.push_back(sv);
                }
            }
        }
        
        n_sv = support_vectors.size();
        n_features = FEATURE_DIM;
        
        std::cout << "  Support vectors: " << n_sv << std::endl;
        std::cout << "  Features: " << n_features << std::endl;
        std::cout << "  Gamma: " << gamma << std::endl;
        
        // Allocate GPU memory
        allocateGPU();
        
        return true;
    }
    
    /**
     * Allocate GPU memory for prediction
     */
    void allocateGPU() {
        if (n_sv == 0) return;
        
        // Flatten support vectors
        std::vector<float> sv_flat(n_sv * n_features);
        for (int i = 0; i < n_sv; i++) {
            for (int j = 0; j < n_features; j++) {
                sv_flat[i * n_features + j] = support_vectors[i][j];
            }
        }
        
        // Allocate and copy to GPU
        CUDA_CHECK(cudaMalloc(&d_support_vectors, n_sv * n_features * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_support_vectors, sv_flat.data(), 
                              n_sv * n_features * sizeof(float), cudaMemcpyHostToDevice));
        
        // Prepare alpha * y (for binary SVM, assume y = sign(alpha))
        std::vector<float> alpha_y(n_sv);
        for (int i = 0; i < n_sv; i++) {
            alpha_y[i] = alpha[i];  // Already signed in ThunderSVM format
        }
        
        CUDA_CHECK(cudaMalloc(&d_alpha_y, n_sv * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_alpha_y, alpha_y.data(), n_sv * sizeof(float), cudaMemcpyHostToDevice));
        
        std::cout << "  GPU memory allocated for SVM prediction\n";
    }
    
    /**
     * Predict using GPU acceleration
     */
    std::vector<int> predict(const std::vector<std::vector<float>>& features) {
        int n_test = features.size();
        std::vector<int> predictions(n_test);
        
        if (n_sv == 0) {
            std::cerr << "Error: Model not loaded!" << std::endl;
            return predictions;
        }
        
        std::cout << "\n🔮 Predicting " << n_test << " samples using GPU...\n";
        Timer timer("SVM Predict");
        
        // Flatten test features
        std::vector<float> X_flat(n_test * n_features);
        for (int i = 0; i < n_test; i++) {
            for (int j = 0; j < n_features; j++) {
                X_flat[i * n_features + j] = features[i][j];
            }
        }
        
        // Allocate GPU memory for test data
        float *d_X, *d_K, *d_decisions;
        CUDA_CHECK(cudaMalloc(&d_X, n_test * n_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K, n_test * n_sv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_decisions, n_test * sizeof(float)));
        
        CUDA_CHECK(cudaMemcpy(d_X, X_flat.data(), n_test * n_features * sizeof(float), cudaMemcpyHostToDevice));
        
        // Compute kernel matrix
        dim3 blockDim(16, 16);
        dim3 gridDim((n_test + 15) / 16, (n_sv + 15) / 16);
        
        rbfKernelMatrixKernel<<<gridDim, blockDim>>>(
            d_X, d_support_vectors, d_K,
            n_test, n_sv, n_features, gamma
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Compute decisions
        int blockSize = 256;
        int gridSize = (n_test + blockSize - 1) / blockSize;
        
        svmPredictKernel<<<gridSize, blockSize>>>(
            d_K, d_alpha_y, d_decisions, n_test, n_sv, bias
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Copy results back
        std::vector<float> decisions(n_test);
        CUDA_CHECK(cudaMemcpy(decisions.data(), d_decisions, n_test * sizeof(float), cudaMemcpyDeviceToHost));
        
        // Convert to class labels
        for (int i = 0; i < n_test; i++) {
            predictions[i] = (decisions[i] > 0) ? 1 : 0;
        }
        
        // Cleanup
        cudaFree(d_X);
        cudaFree(d_K);
        cudaFree(d_decisions);
        
        timer.report("GPU Prediction");
        
        return predictions;
    }
    
    /**
     * Calculate accuracy
     */
    static float accuracy(const std::vector<int>& predictions, const std::vector<int>& labels) {
        int correct = 0;
        for (size_t i = 0; i < predictions.size(); i++) {
            if (predictions[i] == labels[i]) correct++;
        }
        return 100.0f * correct / predictions.size();
    }
    
    /**
     * Save predictions to file
     */
    static void savePredictions(const std::string& filename, 
                                const std::vector<int>& predictions,
                                const std::vector<int>& labels) {
        std::ofstream file(filename);
        file << "prediction,label\n";
        for (size_t i = 0; i < predictions.size(); i++) {
            file << predictions[i] << "," << labels[i] << "\n";
        }
        std::cout << "Predictions saved to: " << filename << std::endl;
    }
};

#endif // SVM_GPU_CU
