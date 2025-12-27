/**
 * @file autoencoder_gpu.h
 * @brief GPU-accelerated autoencoder declarations for fast feature extraction
 * 
 * Uses CUDA kernels for convolution, pooling, and upsampling
 * Much faster than CPU version for large batches
 */

#ifndef AUTOENCODER_GPU_H
#define AUTOENCODER_GPU_H

#include "common.h"
#include <vector>
#include <string>

// Block size for CUDA kernels
#define BLOCK_SIZE 256

// ============================================================================
// CUDA kernel declarations
// ============================================================================

/**
 * Optimized Conv2D + ReLU kernel
 */
__global__ void conv2d_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int H_in, int W_in, int C_in,
    int H_out, int W_out, int C_out,
    int K, int pad, int stride,
    bool use_relu
);

/**
 * Optimized MaxPool2D kernel for 2x2 pooling
 */
__global__ void maxpool2d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int H_in, int W_in, int C,
    int H_out, int W_out,
    int pool_size, int stride
);

/**
 * Upsample (nearest neighbor) kernel
 */
__global__ void upsample_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int H_in, int W_in, int C,
    int H_out, int W_out, int scale
);

/**
 * Sigmoid kernel
 */
__global__ void sigmoid_kernel(float* data, int size);

// ============================================================================
// GPU AUTOENCODER CLASS
// ============================================================================

class AutoencoderGPU {
private:
    // Device pointers for weights
    float *d_enc1_w, *d_enc1_b;  // 3->256
    float *d_enc2_w, *d_enc2_b;  // 256->128
    float *d_dec1_w, *d_dec1_b;  // 128->128
    float *d_dec2_w, *d_dec2_b;  // 128->256
    float *d_dec3_w, *d_dec3_b;  // 256->3
    
    // Intermediate buffers
    float *d_input, *d_conv1, *d_pool1, *d_conv2, *d_latent;
    float *d_dec1, *d_up1, *d_dec2, *d_up2, *d_output;
    
    int max_batch_size = 0;
    bool weights_loaded = false;
    bool decoder_loaded = false;
    
    void allocateBuffers(int batch_size);
    void freeBuffers();
    
public:
    AutoencoderGPU();
    ~AutoencoderGPU();
    
    void freeWeights();
    
    // Load weights from Phase 3 binary file
    bool loadWeights(const std::string& filename, bool loadDecoder = true);
    
    // Extract features for a batch of images (GPU accelerated)
    std::vector<std::vector<float>> extractFeaturesBatch(
        const std::vector<std::vector<float>>& images,
        bool showProgress = true
    );
    
    // Reconstruct images (for verification)
    std::vector<std::vector<float>> reconstructBatch(
        const std::vector<std::vector<float>>& images,
        int batch_size = 64
    );
    
    // Save reconstruction test
    void saveReconstructionTest(const std::vector<std::vector<float>>& images,
                                const std::string& output_dir, int num_samples = 20);
};

#endif // AUTOENCODER_GPU_H
