/**
 * @file autoencoder.h
 * @brief Autoencoder model for feature extraction (inference only)
 * 
 * Phase 4: SVM Integration
 * 
 * This is a simplified encoder-only version that:
 * 1. Loads pre-trained weights from Phase 3
 * 2. Extracts latent features (8x8x128 = 8192 dimensions)
 * 3. Does NOT include decoder or training code
 */

#ifndef AUTOENCODER_H
#define AUTOENCODER_H

#include "common.h"
#include <fstream>

// Simple 4D Tensor for CPU operations
struct Tensor4D {
    std::vector<float> data;
    int batch, height, width, channels;
    
    Tensor4D() : batch(0), height(0), width(0), channels(0) {}
    
    Tensor4D(int n, int h, int w, int c) : batch(n), height(h), width(w), channels(c) {
        data.resize(n * h * w * c, 0.0f);
    }
    
    void resize(int n, int h, int w, int c) {
        batch = n; height = h; width = w; channels = c;
        data.resize(n * h * w * c, 0.0f);
    }
    
    inline float& at(int n, int h, int w, int c) {
        return data[((n * height + h) * width + w) * channels + c];
    }
    
    inline const float& at(int n, int h, int w, int c) const {
        return data[((n * height + h) * width + w) * channels + c];
    }
    
    void fill(float val) {
        std::fill(data.begin(), data.end(), val);
    }
};

// ============================================================================
// CONV2D LAYER (CPU INFERENCE ONLY)
// ============================================================================

class Conv2DInference {
private:
    std::vector<float> weights;  // [outC, inC, kH, kW]
    std::vector<float> bias;     // [outC]
    int inChannels, outChannels, kernelSize, padding, stride;
    bool useReLU;
    
public:
    Conv2DInference(int inCh, int outCh, int kSize, int pad, int str, bool relu = true)
        : inChannels(inCh), outChannels(outCh), kernelSize(kSize), 
          padding(pad), stride(str), useReLU(relu) {
        weights.resize(outCh * inCh * kSize * kSize);
        bias.resize(outCh);
    }
    
    std::vector<float>& getWeights() { return weights; }
    std::vector<float>& getBias() { return bias; }
    
    Tensor4D forward(const Tensor4D& input) {
        int N = input.batch;
        int H_in = input.height;
        int W_in = input.width;
        int H_out = (H_in + 2 * padding - kernelSize) / stride + 1;
        int W_out = (W_in + 2 * padding - kernelSize) / stride + 1;
        
        Tensor4D output(N, H_out, W_out, outChannels);
        
        // Convolution
        for (int n = 0; n < N; n++) {
            for (int oc = 0; oc < outChannels; oc++) {
                for (int oh = 0; oh < H_out; oh++) {
                    for (int ow = 0; ow < W_out; ow++) {
                        float sum = bias[oc];
                        
                        for (int ic = 0; ic < inChannels; ic++) {
                            for (int kh = 0; kh < kernelSize; kh++) {
                                for (int kw = 0; kw < kernelSize; kw++) {
                                    int ih = oh * stride + kh - padding;
                                    int iw = ow * stride + kw - padding;
                                    
                                    if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
                                        float in_val = input.at(n, ih, iw, ic);
                                        // Weight index: [oc, ic, kh, kw]
                                        int w_idx = ((oc * inChannels + ic) * kernelSize + kh) * kernelSize + kw;
                                        sum += in_val * weights[w_idx];
                                    }
                                }
                            }
                        }
                        
                        // ReLU
                        if (useReLU) {
                            sum = std::max(0.0f, sum);
                        }
                        
                        output.at(n, oh, ow, oc) = sum;
                    }
                }
            }
        }
        
        return output;
    }
};

// ============================================================================
// MAX POOLING LAYER
// ============================================================================

class MaxPool2DInference {
private:
    int poolSize, stride;
    
public:
    MaxPool2DInference(int size = 2, int str = 2) : poolSize(size), stride(str) {}
    
    Tensor4D forward(const Tensor4D& input) {
        int N = input.batch;
        int H_in = input.height;
        int W_in = input.width;
        int C = input.channels;
        int H_out = (H_in - poolSize) / stride + 1;
        int W_out = (W_in - poolSize) / stride + 1;
        
        Tensor4D output(N, H_out, W_out, C);
        
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    for (int c = 0; c < C; c++) {
                        float maxVal = -1e30f;
                        
                        for (int ph = 0; ph < poolSize; ph++) {
                            for (int pw = 0; pw < poolSize; pw++) {
                                int ih = oh * stride + ph;
                                int iw = ow * stride + pw;
                                float val = input.at(n, ih, iw, c);
                                if (val > maxVal) maxVal = val;
                            }
                        }
                        
                        output.at(n, oh, ow, c) = maxVal;
                    }
                }
            }
        }
        
        return output;
    }
};

// ============================================================================
// UPSAMPLE LAYER (for decoder)
// ============================================================================

class Upsample2DInference {
private:
    int scaleFactor;
    
public:
    Upsample2DInference(int scale = 2) : scaleFactor(scale) {}
    
    Tensor4D forward(const Tensor4D& input) {
        int N = input.batch;
        int H_in = input.height;
        int W_in = input.width;
        int C = input.channels;
        int H_out = H_in * scaleFactor;
        int W_out = W_in * scaleFactor;
        
        Tensor4D output(N, H_out, W_out, C);
        
        // Nearest neighbor upsampling
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    for (int c = 0; c < C; c++) {
                        int ih = oh / scaleFactor;
                        int iw = ow / scaleFactor;
                        output.at(n, oh, ow, c) = input.at(n, ih, iw, c);
                    }
                }
            }
        }
        
        return output;
    }
};

// ============================================================================
// AUTOENCODER (ENCODER ONLY - FOR FEATURE EXTRACTION)
// ============================================================================

class AutoencoderEncoder {
public:
    // Encoder layers
    Conv2DInference enc_conv1{3, 256, 3, 1, 1, true};    // -> (32,32,256) + ReLU
    MaxPool2DInference enc_pool1{2, 2};                   // -> (16,16,256)
    Conv2DInference enc_conv2{256, 128, 3, 1, 1, true};  // -> (16,16,128) + ReLU
    MaxPool2DInference enc_pool2{2, 2};                   // -> (8,8,128) = LATENT
    
    // Decoder layers (for verification/reconstruction)
    Conv2DInference dec_conv1{128, 128, 3, 1, 1, true};  // -> (8,8,128) + ReLU
    Upsample2DInference dec_up1{2};                       // -> (16,16,128)
    Conv2DInference dec_conv2{128, 256, 3, 1, 1, true};  // -> (16,16,256) + ReLU
    Upsample2DInference dec_up2{2};                       // -> (32,32,256)
    Conv2DInference dec_conv3{256, 3, 3, 1, 1, false};   // -> (32,32,3) NO ReLU
    
    bool decoderLoaded = false;
    
    AutoencoderEncoder() {
        std::cout << "\n========== AUTOENCODER ENCODER ==========\n";
        std::cout << "Phase 4: Feature Extraction for SVM\n";
        std::cout << "\nArchitecture:\n";
        std::cout << "  Input(32x32x3)\n";
        std::cout << "  -> Conv(256) + ReLU -> Pool(16x16)\n";
        std::cout << "  -> Conv(128) + ReLU -> Pool(8x8) = LATENT\n";
        std::cout << "\nOutput: 8x8x128 = 8192 features\n";
        std::cout << "==========================================\n\n";
    }
    
    // Encode: extract latent features
    Tensor4D encode(const Tensor4D& input) {
        auto x = enc_conv1.forward(input);
        x = enc_pool1.forward(x);
        x = enc_conv2.forward(x);
        x = enc_pool2.forward(x);  // (N, 8, 8, 128)
        return x;
    }
    
    // Decode: reconstruct from latent
    Tensor4D decode(const Tensor4D& latent) {
        auto x = dec_conv1.forward(latent);
        x = dec_up1.forward(x);
        x = dec_conv2.forward(x);
        x = dec_up2.forward(x);
        x = dec_conv3.forward(x);  // (N, 32, 32, 3)
        
        // Sigmoid activation (clamp to [0,1])
        for (auto& v : x.data) {
            v = 1.0f / (1.0f + std::exp(-v));
        }
        return x;
    }
    
    // Full forward: encode then decode (for verification)
    Tensor4D forward(const Tensor4D& input) {
        auto latent = encode(input);
        return decode(latent);
    }
    
    // Reconstruct single image (for visualization)
    std::vector<float> reconstruct(const std::vector<float>& image) {
        Tensor4D input(1, 32, 32, 3);
        input.data = image;
        auto output = forward(input);
        return output.data;
    }
    
    // Extract features from single image
    std::vector<float> extractFeatures(const std::vector<float>& image) {
        // Create single-image batch
        Tensor4D input(1, 32, 32, 3);
        input.data = image;
        
        // Forward through encoder
        auto x = encode(input);  // (1, 8, 8, 128)
        
        return x.data;  // 8192 floats
    }
    
    // Extract features from batch of images
    std::vector<std::vector<float>> extractFeaturesBatch(
        const std::vector<std::vector<float>>& images,
        bool showProgress = true
    ) {
        std::vector<std::vector<float>> features;
        features.reserve(images.size());
        
        ProgressBar progress(images.size());
        
        for (size_t i = 0; i < images.size(); i++) {
            features.push_back(extractFeatures(images[i]));
            
            if (showProgress && (i + 1) % 100 == 0) {
                progress.update(100);
            }
        }
        
        if (showProgress) {
            progress.finish();
        }
        
        return features;
    }
    
    // Load weights from Phase 3 binary file
    bool loadWeights(const std::string& filename, bool loadDecoder = true) {
        std::cout << "Loading encoder weights from: " << filename << std::endl;
        
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open weights file!" << std::endl;
            return false;
        }
        
        // Load order must match Phase 3 save order:
        // enc_conv1, enc_conv2, dec_conv1, dec_conv2, dec_conv3
        // We only need enc_conv1 and enc_conv2
        
        auto loadConv = [&file](Conv2DInference& conv) {
            auto& w = conv.getWeights();
            auto& b = conv.getBias();
            file.read(reinterpret_cast<char*>(w.data()), w.size() * sizeof(float));
            file.read(reinterpret_cast<char*>(b.data()), b.size() * sizeof(float));
        };
        
        loadConv(enc_conv1);
        loadConv(enc_conv2);
        
        std::cout << "  Loaded enc_conv1: " << enc_conv1.getWeights().size() << " weights, " 
                  << enc_conv1.getBias().size() << " bias\n";
        std::cout << "  Loaded enc_conv2: " << enc_conv2.getWeights().size() << " weights, "
                  << enc_conv2.getBias().size() << " bias\n";
        
        if (loadDecoder) {
            loadConv(dec_conv1);
            loadConv(dec_conv2);
            loadConv(dec_conv3);
            
            std::cout << "  Loaded dec_conv1: " << dec_conv1.getWeights().size() << " weights\n";
            std::cout << "  Loaded dec_conv2: " << dec_conv2.getWeights().size() << " weights\n";
            std::cout << "  Loaded dec_conv3: " << dec_conv3.getWeights().size() << " weights\n";
            decoderLoaded = true;
        }
        
        std::cout << "Weights loaded successfully!\n";
        
        return true;
    }
    
    // Save reconstructed images for verification
    void saveReconstructionTest(const std::vector<std::vector<float>>& images,
                                const std::string& output_dir, int num_samples = 10) {
        if (!decoderLoaded) {
            std::cerr << "Decoder not loaded! Cannot reconstruct." << std::endl;
            return;
        }
        
        std::cout << "\nSaving reconstruction test samples..." << std::endl;
        
        // Save original and reconstructed as raw binary for Python visualization
        std::string orig_file = output_dir + "/test_original.bin";
        std::string recon_file = output_dir + "/test_reconstructed.bin";
        
        std::ofstream f_orig(orig_file, std::ios::binary);
        std::ofstream f_recon(recon_file, std::ios::binary);
        
        int n = std::min(num_samples, (int)images.size());
        f_orig.write(reinterpret_cast<const char*>(&n), sizeof(int));
        f_recon.write(reinterpret_cast<const char*>(&n), sizeof(int));
        
        for (int i = 0; i < n; i++) {
            // Original
            f_orig.write(reinterpret_cast<const char*>(images[i].data()), 
                        images[i].size() * sizeof(float));
            
            // Reconstructed
            auto recon = reconstruct(images[i]);
            f_recon.write(reinterpret_cast<const char*>(recon.data()), 
                         recon.size() * sizeof(float));
        }
        
        std::cout << "  Saved " << n << " original images to: " << orig_file << std::endl;
        std::cout << "  Saved " << n << " reconstructed images to: " << recon_file << std::endl;
    }
};

#endif // AUTOENCODER_H
