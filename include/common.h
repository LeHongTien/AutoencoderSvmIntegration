/**
 * @file common.h
 * @brief Common utilities for Phase 4: SVM Integration
 * 
 * Contains Timer, ProgressBar, CUDA macros, and constants
 */

#ifndef COMMON_H
#define COMMON_H

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>

// CUDA headers
#include <cuda_runtime.h>

// Constants for Phase 4
constexpr int IMAGE_SIZE = 32;
constexpr int CHANNELS = 3;
constexpr int NUM_CLASSES = 10;

// Latent space dimensions from Phase 3
constexpr int LATENT_H = 8;
constexpr int LATENT_W = 8;
constexpr int LATENT_C = 128;
constexpr int FEATURE_DIM = LATENT_H * LATENT_W * LATENT_C;  // 8192

// CUDA error checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(1); \
    } \
} while(0)

// ============================================================================
// Timer class
// ============================================================================

class Timer {
private:
    std::chrono::high_resolution_clock::time_point start_time;
    std::string name;

public:
    Timer(const std::string& name = "Timer") : name(name) {
        start_time = std::chrono::high_resolution_clock::now();
    }

    double elapsed() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(now - start_time).count();
    }

    void reset() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    void report(const std::string& msg = "") const {
        double t = elapsed();
        if (msg.empty()) {
            std::cout << "[" << name << "] " << std::fixed << std::setprecision(3) << t << " seconds" << std::endl;
        } else {
            std::cout << "[" << msg << "] " << std::fixed << std::setprecision(3) << t << " seconds" << std::endl;
        }
    }
};

// ============================================================================
// Progress bar
// ============================================================================

class ProgressBar {
private:
    int total;
    int current;
    int bar_width;
    std::chrono::high_resolution_clock::time_point start_time;

public:
    ProgressBar(int total, int bar_width = 50) : total(total), current(0), bar_width(bar_width) {
        start_time = std::chrono::high_resolution_clock::now();
        display();
    }

    void update(int n = 1) {
        current += n;
        display();
    }

    void display() {
        float progress = (float)current / total;
        int filled = (int)(progress * bar_width);

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(now - start_time).count();
        double eta = (current > 0) ? (elapsed / current) * (total - current) : 0;

        std::cout << "\r  [";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled) std::cout << "█";
            else std::cout << "░";
        }
        std::cout << "] " << std::setw(3) << (int)(progress * 100) << "% ";
        std::cout << current << "/" << total << " ";
        std::cout << "ETA: " << std::fixed << std::setprecision(1) << eta << "s   " << std::flush;
    }

    void finish() {
        current = total;
        display();
        std::cout << std::endl;
    }
};

#endif // COMMON_H
