/**
 * @file common.h
 * @brief Common definitions for Phase 4: SVM Integration
 * 
 * Shared types and utilities for SVM classification using autoencoder features.
 */

#ifndef COMMON_H
#define COMMON_H

#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cuda_runtime.h>

// ============ CUDA Error Checking ============
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ============ Constants ============
constexpr int CIFAR10_IMG_SIZE = 32;
constexpr int CIFAR10_CHANNELS = 3;
constexpr int CIFAR10_NUM_CLASSES = 10;
constexpr int CIFAR10_TRAIN_SIZE = 50000;
constexpr int CIFAR10_TEST_SIZE = 10000;

// Latent space dimensions (after encoder)
constexpr int LATENT_H = 8;
constexpr int LATENT_W = 8;
constexpr int LATENT_C = 128;
constexpr int FEATURE_DIM = LATENT_H * LATENT_W * LATENT_C;  // 8192

// ============ CIFAR-10 Class Names ============
const std::vector<std::string> CIFAR10_CLASSES = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
};

// ============ Timer Utility ============
class Timer {
private:
    std::chrono::high_resolution_clock::time_point start_time;
    std::string name;
    
public:
    Timer(const std::string& timer_name = "Timer") : name(timer_name) {
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    double elapsed() const {
        auto end_time = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(end_time - start_time).count();
    }
    
    void report(const std::string& msg = "") const {
        double time = elapsed();
        std::cout << "  [" << name << "] " << msg << ": " << std::fixed 
                  << std::setprecision(2) << time << "s";
        if (time > 60) {
            std::cout << " (" << time/60.0 << " min)";
        }
        std::cout << std::endl;
    }
};

// ============ Progress Bar ============
class ProgressBar {
private:
    int total;
    int current;
    int bar_width;
    std::chrono::high_resolution_clock::time_point start_time;
    
public:
    ProgressBar(int total_items, int width = 50) 
        : total(total_items), current(0), bar_width(width) {
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    void update(int n = 1) {
        current += n;
        display();
    }
    
    void display() const {
        float progress = static_cast<float>(current) / total;
        int pos = static_cast<int>(bar_width * progress);
        
        auto now = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(now - start_time).count();
        double eta = (progress > 0) ? (elapsed / progress - elapsed) : 0;
        
        std::cout << "\r  [";
        for (int i = 0; i < bar_width; ++i) {
            if (i < pos) std::cout << "=";
            else if (i == pos) std::cout << ">";
            else std::cout << " ";
        }
        std::cout << "] " << std::fixed << std::setprecision(1) 
                  << (progress * 100.0) << "% | "
                  << current << "/" << total << " | "
                  << "ETA: " << std::setprecision(0) << eta << "s    " << std::flush;
    }
    
    void finish() const {
        std::cout << std::endl;
    }
};

#endif // COMMON_H
