/**
 * @file main.cu
 * @brief Main program for Phase 4: SVM Integration
 * 
 * Pipeline:
 * 1. Load CIFAR-10 dataset
 * 2. Load pre-trained autoencoder weights from Phase 3
 * 3. Extract features using encoder (GPU accelerated)
 * 4. Save features for cuML training
 * 
 * Usage:
 *   ./svm_integration extract <cifar_path> <weights_path> <output_dir>
 */

#include "common.h"
#include "cifar10.h"
#include "autoencoder_gpu.h"
#include "svm_gpu.h"

// Include CUDA implementations
#include "autoencoder_gpu.cu"
#include "svm_gpu.cu"

void printUsage(const char* prog) {
    std::cout << "\nUsage:\n";
    std::cout << "  " << prog << " extract <cifar_path> <weights_path> <output_dir>\n";
    std::cout << "\nExamples:\n";
    std::cout << "  " << prog << " extract ./cifar-10-batches-bin ./autoencoder_weights.bin ./output\n";
}

/**
 * Extract features from CIFAR-10 using pre-trained autoencoder (GPU accelerated)
 */
int extractFeatures(const std::string& cifar_path, 
                    const std::string& weights_path,
                    const std::string& output_dir) {
    std::cout << "\n";
    std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
    std::cout << "║     PHASE 4: SVM INTEGRATION - FEATURE EXTRACTION (GPU)      ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════════╝\n\n";
    
    Timer total_timer("Total");
    
    // 1. Load CIFAR-10
    CIFAR10Loader cifar;
    if (!cifar.load(cifar_path)) {
        std::cerr << "Failed to load CIFAR-10 dataset!" << std::endl;
        return 1;
    }
    
    // 2. Load autoencoder weights to GPU (including decoder for verification)
    AutoencoderGPU encoder;
    if (!encoder.loadWeights(weights_path, true)) {  // true = load decoder too
        std::cerr << "Failed to load autoencoder weights!" << std::endl;
        return 1;
    }
    
    // Create output directory
    std::string mkdir_cmd = "mkdir -p " + output_dir;
    int ret __attribute__((unused)) = system(mkdir_cmd.c_str());
    
    // 2.5 Save reconstruction test (for visual verification)
    std::cout << "\n========== SAVING RECONSTRUCTION TEST ==========\n";
    encoder.saveReconstructionTest(cifar.test_images, output_dir, 20);
    
    // 3. Extract training features (GPU accelerated with batch processing)
    std::cout << "\n========== EXTRACTING TRAINING FEATURES (GPU) ==========\n";
    Timer train_timer("Train Features");
    auto train_features = encoder.extractFeaturesBatch(cifar.train_images, true);
    train_timer.report("Extraction");
    std::cout << "  Features shape: " << train_features.size() << " x " << train_features[0].size() << std::endl;
    
    // 4. Extract test features (GPU accelerated)
    std::cout << "\n========== EXTRACTING TEST FEATURES (GPU) ==========\n";
    Timer test_timer("Test Features");
    auto test_features = encoder.extractFeaturesBatch(cifar.test_images, true);
    test_timer.report("Extraction");
    
    // 5. Save features to both formats
    std::cout << "\n========== SAVING FEATURES ==========\n";
    
    // Binary format (for cuML - faster to load)
    std::string train_bin = output_dir + "/train_features.bin";
    std::string test_bin = output_dir + "/test_features.bin";
    SVMClassifierGPU::saveBinaryFormat(train_bin, train_features, cifar.train_labels);
    SVMClassifierGPU::saveBinaryFormat(test_bin, test_features, cifar.test_labels);
    
    // Also save test labels separately for visualization
    SVMClassifierGPU::saveLabels(output_dir + "/test_labels.txt", cifar.test_labels);
    
    // 6. Summary
    std::cout << "\n========== SUMMARY ==========\n";
    std::cout << "  Training features: " << train_bin << std::endl;
    std::cout << "  Test features: " << test_bin << std::endl;
    std::cout << "  Feature dimension: " << FEATURE_DIM << std::endl;
    total_timer.report("Total time");
    
    std::cout << "\n========== NEXT STEPS ==========\n";
    std::cout << "Train SVM using cuML:\n";
    std::cout << "  python train_svm_cuml.py --train " << train_bin << " --test " << test_bin << " --output " << output_dir << "\n";
    std::cout << "\n";
    
    return 0;
}

/**
 * Load SVM model and predict (for custom GPU implementation)
 */
int predictSVM(const std::string& features_path,
               const std::string& model_path,
               const std::string& output_path) {
    std::cout << "\n";
    std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
    std::cout << "║     PHASE 4: SVM INTEGRATION - PREDICTION                    ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════════╝\n\n";
    
    // Note: For actual predictions, we recommend using ThunderSVM directly
    // This is a placeholder for potential custom GPU implementation
    
    std::cout << "For prediction, please use ThunderSVM:\n";
    std::cout << "  thundersvm-predict " << features_path << " " << model_path << " " << output_path << "\n";
    
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }
    
    std::string command = argv[1];
    
    if (command == "extract" && argc >= 5) {
        return extractFeatures(argv[2], argv[3], argv[4]);
    }
    else if (command == "predict" && argc >= 5) {
        return predictSVM(argv[2], argv[3], argv[4]);
    }
    else {
        printUsage(argv[0]);
        return 1;
    }
}
