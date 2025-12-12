/**
 * @file autoencoder_gpu.cu
 * @brief GPU-accelerated autoencoder for fast feature extraction
 * 
 * Uses CUDA kernels for convolution, pooling, and upsampling
 * Much faster than CPU version for large batches
 * 
 * Optimizations:
 * - Batch processing (256 images at a time)
 * - All operations on GPU (no CPU-GPU transfer between layers)
 * - Coalesced memory access patterns
 */

#ifndef AUTOENCODER_GPU_CU
#define AUTOENCODER_GPU_CU

#include "common.h"
#include <fstream>
#include <cuda_runtime.h>

// Block size for kernels
#define BLOCK_SIZE 256

// Use CUDA_CHECK from common.h (don't redefine)

// ============================================================================
// OPTIMIZED CUDA KERNELS
// ============================================================================

/**
 * Optimized Conv2D + ReLU kernel
 * Uses loop unrolling for 3x3 kernels
 */
__global__ void conv2d_relu_kernel(
    const float* __restrict__ input,   // [N, H_in, W_in, C_in]
    const float* __restrict__ weight,  // [C_out, C_in, K, K]
    const float* __restrict__ bias,    // [C_out]
    float* __restrict__ output,        // [N, H_out, W_out, C_out]
    int N, int H_in, int W_in, int C_in,
    int H_out, int W_out, int C_out,
    int K, int pad, int stride,
    bool use_relu
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H_out * W_out * C_out;
    
    if (idx >= total) return;
    
    int oc = idx % C_out;
    int ow = (idx / C_out) % W_out;
    int oh = (idx / (C_out * W_out)) % H_out;
    int n = idx / (C_out * W_out * H_out);
    
    float sum = bias[oc];
    
    // Weight layout from Phase 3: [K, K, C_in, C_out]
    // NOT [C_out, C_in, K, K]
    #pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        #pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            int ih = oh * stride + kh - pad;
            int iw = ow * stride + kw - pad;
            
            if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
                for (int ic = 0; ic < C_in; ic++) {
                    int in_idx = ((n * H_in + ih) * W_in + iw) * C_in + ic;
                    // Phase 3 weight layout: ((kh * K + kw) * C_in + ic) * C_out + oc
                    int w_idx = ((kh * K + kw) * C_in + ic) * C_out + oc;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
    }
    
    // Fused ReLU
    output[idx] = use_relu ? fmaxf(sum, 0.0f) : sum;
}

/**
 * Optimized MaxPool2D kernel for 2x2 pooling
 */
__global__ void maxpool2d_kernel(
    const float* __restrict__ input,   // [N, H_in, W_in, C]
    float* __restrict__ output,        // [N, H_out, W_out, C]
    int N, int H_in, int W_in, int C,
    int H_out, int W_out,
    int pool_size, int stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H_out * W_out * C;
    
    if (idx >= total) return;
    
    int c = idx % C;
    int ow = (idx / C) % W_out;
    int oh = (idx / (C * W_out)) % H_out;
    int n = idx / (C * W_out * H_out);
    
    int ih_base = oh * stride;
    int iw_base = ow * stride;
    
    // Optimized for 2x2 pooling - unrolled
    float v00 = input[((n * H_in + ih_base) * W_in + iw_base) * C + c];
    float v01 = input[((n * H_in + ih_base) * W_in + iw_base + 1) * C + c];
    float v10 = input[((n * H_in + ih_base + 1) * W_in + iw_base) * C + c];
    float v11 = input[((n * H_in + ih_base + 1) * W_in + iw_base + 1) * C + c];
    
    output[idx] = fmaxf(fmaxf(v00, v01), fmaxf(v10, v11));
}

/**
 * Upsample (nearest neighbor) kernel
 */
__global__ void upsample_kernel(
    const float* __restrict__ input,   // [N, H_in, W_in, C]
    float* __restrict__ output,        // [N, H_out, W_out, C]
    int N, int H_in, int W_in, int C,
    int H_out, int W_out, int scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H_out * W_out * C;
    
    if (idx >= total) return;
    
    int c = idx % C;
    int ow = (idx / C) % W_out;
    int oh = (idx / (C * W_out)) % H_out;
    int n = idx / (C * W_out * H_out);
    
    int ih = oh / scale;
    int iw = ow / scale;
    
    int in_idx = ((n * H_in + ih) * W_in + iw) * C + c;
    output[idx] = input[in_idx];
}

/**
 * Sigmoid kernel
 */
__global__ void sigmoid_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = 1.0f / (1.0f + expf(-data[idx]));
    }
}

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
    
    // Intermediate buffers (will be allocated per batch)
    float *d_input, *d_conv1, *d_pool1, *d_conv2, *d_latent;
    float *d_dec1, *d_up1, *d_dec2, *d_up2, *d_output;
    
    int max_batch_size = 0;
    bool weights_loaded = false;
    bool decoder_loaded = false;
    
    void allocateBuffers(int batch_size) {
        if (batch_size <= max_batch_size) return;
        
        freeBuffers();
        max_batch_size = batch_size;
        
        // Encoder buffers
        CUDA_CHECK(cudaMalloc(&d_input, batch_size * 32 * 32 * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv1, batch_size * 32 * 32 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pool1, batch_size * 16 * 16 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv2, batch_size * 16 * 16 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_latent, batch_size * 8 * 8 * 128 * sizeof(float)));
        
        // Decoder buffers
        CUDA_CHECK(cudaMalloc(&d_dec1, batch_size * 8 * 8 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up1, batch_size * 16 * 16 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dec2, batch_size * 16 * 16 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up2, batch_size * 32 * 32 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, batch_size * 32 * 32 * 3 * sizeof(float)));
    }
    
    void freeBuffers() {
        if (max_batch_size == 0) return;
        cudaFree(d_input); cudaFree(d_conv1); cudaFree(d_pool1);
        cudaFree(d_conv2); cudaFree(d_latent);
        cudaFree(d_dec1); cudaFree(d_up1); cudaFree(d_dec2);
        cudaFree(d_up2); cudaFree(d_output);
        max_batch_size = 0;
    }
    
public:
    AutoencoderGPU() {
        d_enc1_w = d_enc1_b = d_enc2_w = d_enc2_b = nullptr;
        d_dec1_w = d_dec1_b = d_dec2_w = d_dec2_b = nullptr;
        d_dec3_w = d_dec3_b = nullptr;
        d_input = d_conv1 = d_pool1 = d_conv2 = d_latent = nullptr;
        d_dec1 = d_up1 = d_dec2 = d_up2 = d_output = nullptr;
    }
    
    ~AutoencoderGPU() {
        freeWeights();
        freeBuffers();
    }
    
    void freeWeights() {
        if (d_enc1_w) cudaFree(d_enc1_w);
        if (d_enc1_b) cudaFree(d_enc1_b);
        if (d_enc2_w) cudaFree(d_enc2_w);
        if (d_enc2_b) cudaFree(d_enc2_b);
        if (d_dec1_w) cudaFree(d_dec1_w);
        if (d_dec1_b) cudaFree(d_dec1_b);
        if (d_dec2_w) cudaFree(d_dec2_w);
        if (d_dec2_b) cudaFree(d_dec2_b);
        if (d_dec3_w) cudaFree(d_dec3_w);
        if (d_dec3_b) cudaFree(d_dec3_b);
        weights_loaded = false;
        decoder_loaded = false;
    }
    
    bool loadWeights(const std::string& filename, bool loadDecoder = true) {
        std::cout << "Loading weights from: " << filename << std::endl;
        
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open weights file!" << std::endl;
            return false;
        }
        
        auto loadLayer = [&](float** d_w, float** d_b, int w_size, int b_size, const char* name) {
            std::vector<float> w(w_size), b(b_size);
            file.read(reinterpret_cast<char*>(w.data()), w_size * sizeof(float));
            file.read(reinterpret_cast<char*>(b.data()), b_size * sizeof(float));
            
            CUDA_CHECK(cudaMalloc(d_w, w_size * sizeof(float)));
            CUDA_CHECK(cudaMalloc(d_b, b_size * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(*d_w, w.data(), w_size * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(*d_b, b.data(), b_size * sizeof(float), cudaMemcpyHostToDevice));
            
            std::cout << "  Loaded " << name << ": " << w_size << " weights, " << b_size << " bias\n";
        };
        
        // Encoder
        loadLayer(&d_enc1_w, &d_enc1_b, 3*256*3*3, 256, "enc_conv1");
        loadLayer(&d_enc2_w, &d_enc2_b, 256*128*3*3, 128, "enc_conv2");
        weights_loaded = true;
        
        if (loadDecoder) {
            loadLayer(&d_dec1_w, &d_dec1_b, 128*128*3*3, 128, "dec_conv1");
            loadLayer(&d_dec2_w, &d_dec2_b, 128*256*3*3, 256, "dec_conv2");
            loadLayer(&d_dec3_w, &d_dec3_b, 256*3*3*3, 3, "dec_conv3");
            decoder_loaded = true;
        }
        
        std::cout << "✅ Weights loaded to GPU successfully!\n";
        return true;
    }
    
    // Extract features for a batch of images (GPU accelerated)
    std::vector<std::vector<float>> extractFeaturesBatch(
        const std::vector<std::vector<float>>& images,
        bool showProgress = true
    ) {
        if (!weights_loaded) {
            std::cerr << "Error: Weights not loaded!" << std::endl;
            return {};
        }
        
        int n_images = images.size();
        std::vector<std::vector<float>> all_features(n_images);
        
        ProgressBar progress(n_images);
        
        int batch_size = 256;  // Process 256 images at a time
        
        for (int start = 0; start < n_images; start += batch_size) {
            int end = std::min(start + batch_size, n_images);
            int current_batch = end - start;
            
            allocateBuffers(current_batch);
            
            // Copy input images to GPU
            std::vector<float> batch_data(current_batch * 32 * 32 * 3);
            for (int i = 0; i < current_batch; i++) {
                std::copy(images[start + i].begin(), images[start + i].end(),
                         batch_data.begin() + i * 32 * 32 * 3);
            }
            CUDA_CHECK(cudaMemcpy(d_input, batch_data.data(), 
                                  batch_data.size() * sizeof(float), 
                                  cudaMemcpyHostToDevice));
            
            // Forward through encoder
            int threads = 256;
            int blocks;
            
            // Conv1: [N,32,32,3] -> [N,32,32,256]
            int total = current_batch * 32 * 32 * 256;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_input, d_enc1_w, d_enc1_b, d_conv1,
                current_batch, 32, 32, 3, 32, 32, 256,
                3, 1, 1, true);
            
            // Pool1: [N,32,32,256] -> [N,16,16,256]
            total = current_batch * 16 * 16 * 256;
            blocks = (total + threads - 1) / threads;
            maxpool2d_kernel<<<blocks, threads>>>(
                d_conv1, d_pool1,
                current_batch, 32, 32, 256, 16, 16, 2, 2);
            
            // Conv2: [N,16,16,256] -> [N,16,16,128]
            total = current_batch * 16 * 16 * 128;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_pool1, d_enc2_w, d_enc2_b, d_conv2,
                current_batch, 16, 16, 256, 16, 16, 128,
                3, 1, 1, true);
            
            // Pool2: [N,16,16,128] -> [N,8,8,128]
            total = current_batch * 8 * 8 * 128;
            blocks = (total + threads - 1) / threads;
            maxpool2d_kernel<<<blocks, threads>>>(
                d_conv2, d_latent,
                current_batch, 16, 16, 128, 8, 8, 2, 2);
            
            CUDA_CHECK(cudaDeviceSynchronize());
            
            // Copy features back to CPU
            std::vector<float> latent_data(current_batch * 8 * 8 * 128);
            CUDA_CHECK(cudaMemcpy(latent_data.data(), d_latent,
                                  latent_data.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            
            // Split into individual feature vectors
            for (int i = 0; i < current_batch; i++) {
                all_features[start + i].assign(
                    latent_data.begin() + i * 8192,
                    latent_data.begin() + (i + 1) * 8192);
            }
            
            if (showProgress) {
                progress.update(current_batch);
            }
        }
        
        if (showProgress) {
            progress.finish();
        }
        
        return all_features;
    }
    
    // Reconstruct images (for verification)
    std::vector<std::vector<float>> reconstructBatch(
        const std::vector<std::vector<float>>& images,
        int batch_size = 64
    ) {
        if (!decoder_loaded) {
            std::cerr << "Error: Decoder not loaded!" << std::endl;
            return {};
        }
        
        int n_images = images.size();
        std::vector<std::vector<float>> all_outputs(n_images);
        
        for (int start = 0; start < n_images; start += batch_size) {
            int end = std::min(start + batch_size, n_images);
            int current_batch = end - start;
            
            allocateBuffers(current_batch);
            
            // Copy input images to GPU
            std::vector<float> batch_data(current_batch * 32 * 32 * 3);
            for (int i = 0; i < current_batch; i++) {
                std::copy(images[start + i].begin(), images[start + i].end(),
                         batch_data.begin() + i * 32 * 32 * 3);
            }
            CUDA_CHECK(cudaMemcpy(d_input, batch_data.data(), 
                                  batch_data.size() * sizeof(float), 
                                  cudaMemcpyHostToDevice));
            
            int threads = 256;
            int blocks, total;
            
            // ===== ENCODER =====
            // Conv1 + Pool1
            total = current_batch * 32 * 32 * 256;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_input, d_enc1_w, d_enc1_b, d_conv1,
                current_batch, 32, 32, 3, 32, 32, 256, 3, 1, 1, true);
            
            total = current_batch * 16 * 16 * 256;
            blocks = (total + threads - 1) / threads;
            maxpool2d_kernel<<<blocks, threads>>>(
                d_conv1, d_pool1, current_batch, 32, 32, 256, 16, 16, 2, 2);
            
            // Conv2 + Pool2
            total = current_batch * 16 * 16 * 128;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_pool1, d_enc2_w, d_enc2_b, d_conv2,
                current_batch, 16, 16, 256, 16, 16, 128, 3, 1, 1, true);
            
            total = current_batch * 8 * 8 * 128;
            blocks = (total + threads - 1) / threads;
            maxpool2d_kernel<<<blocks, threads>>>(
                d_conv2, d_latent, current_batch, 16, 16, 128, 8, 8, 2, 2);
            
            // ===== DECODER =====
            // Dec Conv1
            total = current_batch * 8 * 8 * 128;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_latent, d_dec1_w, d_dec1_b, d_dec1,
                current_batch, 8, 8, 128, 8, 8, 128, 3, 1, 1, true);
            
            // Upsample1
            total = current_batch * 16 * 16 * 128;
            blocks = (total + threads - 1) / threads;
            upsample_kernel<<<blocks, threads>>>(
                d_dec1, d_up1, current_batch, 8, 8, 128, 16, 16, 2);
            
            // Dec Conv2
            total = current_batch * 16 * 16 * 256;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_up1, d_dec2_w, d_dec2_b, d_dec2,
                current_batch, 16, 16, 128, 16, 16, 256, 3, 1, 1, true);
            
            // Upsample2
            total = current_batch * 32 * 32 * 256;
            blocks = (total + threads - 1) / threads;
            upsample_kernel<<<blocks, threads>>>(
                d_dec2, d_up2, current_batch, 16, 16, 256, 32, 32, 2);
            
            // Dec Conv3 (no ReLU) + Sigmoid
            total = current_batch * 32 * 32 * 3;
            blocks = (total + threads - 1) / threads;
            conv2d_relu_kernel<<<blocks, threads>>>(
                d_up2, d_dec3_w, d_dec3_b, d_output,
                current_batch, 32, 32, 256, 32, 32, 3, 3, 1, 1, false);
            
            // No Sigmoid - Phase 3 doesn't use it
            
            CUDA_CHECK(cudaDeviceSynchronize());
            
            // Copy output back to CPU
            std::vector<float> output_data(current_batch * 32 * 32 * 3);
            CUDA_CHECK(cudaMemcpy(output_data.data(), d_output,
                                  output_data.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            
            // Split into individual images
            for (int i = 0; i < current_batch; i++) {
                all_outputs[start + i].assign(
                    output_data.begin() + i * 32 * 32 * 3,
                    output_data.begin() + (i + 1) * 32 * 32 * 3);
            }
        }
        
        return all_outputs;
    }
    
    // Save reconstruction test
    void saveReconstructionTest(const std::vector<std::vector<float>>& images,
                                const std::string& output_dir, int num_samples = 20) {
        if (!decoder_loaded) {
            std::cerr << "Decoder not loaded!" << std::endl;
            return;
        }
        
        std::cout << "\nGenerating reconstruction test..." << std::endl;
        
        int n = std::min(num_samples, (int)images.size());
        std::vector<std::vector<float>> subset(images.begin(), images.begin() + n);
        
        auto reconstructed = reconstructBatch(subset);
        
        // Save to binary files
        std::string orig_file = output_dir + "/test_original.bin";
        std::string recon_file = output_dir + "/test_reconstructed.bin";
        
        std::ofstream f_orig(orig_file, std::ios::binary);
        std::ofstream f_recon(recon_file, std::ios::binary);
        
        f_orig.write(reinterpret_cast<const char*>(&n), sizeof(int));
        f_recon.write(reinterpret_cast<const char*>(&n), sizeof(int));
        
        for (int i = 0; i < n; i++) {
            f_orig.write(reinterpret_cast<const char*>(subset[i].data()), 
                        subset[i].size() * sizeof(float));
            f_recon.write(reinterpret_cast<const char*>(reconstructed[i].data()), 
                         reconstructed[i].size() * sizeof(float));
        }
        
        std::cout << "  Saved " << n << " reconstruction samples\n";
    }
};

#endif // AUTOENCODER_GPU_CU
