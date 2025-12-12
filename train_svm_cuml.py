#!/usr/bin/env python3
"""
Phase 4: SVM Training using cuML (GPU-accelerated)

This script trains an SVM classifier using cuML's GPU-accelerated implementation.
Features are extracted by the C++/CUDA program and saved as binary/libsvm files.

Usage:
    python train_svm_cuml.py --train ./output/train_features.bin \
                             --test ./output/test_features.bin \
                             --output ./output
"""

import numpy as np
import cuml
from cuml.svm import SVC
from cuml.metrics import accuracy_score
import time
import os
import argparse

print(f"cuML version: {cuml.__version__}")

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def load_features_binary(filepath):
    """
    Load features from binary file.
    Format: [n_samples (int32), n_features (int32), features (float32), labels (int32)]
    """
    print(f"📂 Loading features from: {filepath}")
    
    with open(filepath, 'rb') as f:
        n_samples = np.frombuffer(f.read(4), dtype=np.int32)[0]
        n_features = np.frombuffer(f.read(4), dtype=np.int32)[0]
        
        # Read features
        features = np.frombuffer(f.read(n_samples * n_features * 4), dtype=np.float32)
        features = features.reshape(n_samples, n_features)
        
        # Read labels
        labels = np.frombuffer(f.read(n_samples * 4), dtype=np.int32)
    
    print(f"   Samples: {n_samples}, Features: {n_features}")
    return features, labels


def load_features_libsvm(filepath):
    """
    Load features from libsvm format file.
    """
    print(f"📂 Loading features from: {filepath}")
    
    features = []
    labels = []
    
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            
            label = int(float(parts[0]))
            labels.append(label)
            
            # Parse features
            feat = {}
            for p in parts[1:]:
                if ':' in p:
                    idx, val = p.split(':')
                    feat[int(idx)] = float(val)
            features.append(feat)
            
            if (line_num + 1) % 10000 == 0:
                print(f"   Loaded {line_num + 1} samples...")
    
    # Convert to dense array
    n_samples = len(labels)
    max_feat = max(max(f.keys()) if f else 0 for f in features)
    n_features = max_feat
    
    print(f"   Converting to dense array...")
    X = np.zeros((n_samples, n_features), dtype=np.float32)
    for i, feat in enumerate(features):
        for idx, val in feat.items():
            X[i, idx-1] = val  # libsvm is 1-indexed
    
    print(f"   Samples: {n_samples}, Features: {n_features}")
    return X, np.array(labels, dtype=np.int32)


def train_svm_cuml(X_train, y_train, X_test, y_test, C=10.0, gamma=0.001, kernel='rbf'):
    """
    Train SVM using cuML on GPU.
    """
    print("\n" + "="*60)
    print("🚀 TRAINING SVM WITH cuML (GPU)")
    print("="*60)
    
    print(f"\n📋 Parameters:")
    print(f"   Kernel: {kernel}")
    print(f"   C: {C}")
    print(f"   Gamma: {gamma}")
    print(f"   Training samples: {len(y_train)}")
    print(f"   Test samples: {len(y_test)}")
    print(f"   Features: {X_train.shape[1]}")
    
    # Create SVM classifier
    print("\n🎯 Creating SVM classifier...")
    svc = SVC(
        C=C,
        kernel=kernel,
        gamma=gamma,
        cache_size=2000,  # MB - increase for better performance
        verbose=True
    )
    
    # Training
    print("\n🏋️ Training SVM...")
    start_time = time.time()
    
    svc.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"\n✅ Training completed!")
    print(f"   Time: {train_time:.2f} seconds")
    print(f"   Support vectors: {svc.n_support_}")
    
    # Prediction on training set
    print("\n🔮 Predicting on training set...")
    start_time = time.time()
    train_pred = svc.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"   Training accuracy: {train_acc * 100:.2f}%")
    
    # Prediction on test set
    print("\n🔮 Predicting on test set...")
    start_time = time.time()
    test_pred = svc.predict(X_test)
    predict_time = time.time() - start_time
    
    test_acc = accuracy_score(y_test, test_pred)
    print(f"   Test accuracy: {test_acc * 100:.2f}%")
    print(f"   Prediction time: {predict_time:.2f} seconds")
    
    # Convert predictions to numpy
    predictions = np.asarray(test_pred).astype(np.int32)
    
    return predictions, svc, test_acc * 100


def print_classification_report(predictions, labels):
    """
    Print per-class accuracy.
    """
    print("\n" + "="*60)
    print("📊 PER-CLASS ACCURACY")
    print("="*60)
    
    for i, class_name in enumerate(CIFAR10_CLASSES):
        mask = (labels == i)
        if mask.sum() > 0:
            class_acc = (predictions[mask] == labels[mask]).mean() * 100
            print(f"   {class_name:12s}: {class_acc:5.2f}%")
    
    overall_acc = (predictions == labels).mean() * 100
    print(f"\n   {'Overall':12s}: {overall_acc:5.2f}%")


def save_results(output_dir, predictions, labels):
    """
    Save predictions and labels to files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save predictions
    pred_file = os.path.join(output_dir, 'predictions.txt')
    np.savetxt(pred_file, predictions, fmt='%d')
    print(f"✅ Predictions saved to: {pred_file}")
    
    # Save labels
    label_file = os.path.join(output_dir, 'test_labels.txt')
    np.savetxt(label_file, labels, fmt='%d')
    print(f"✅ Labels saved to: {label_file}")


def main():
    parser = argparse.ArgumentParser(description='Train SVM with cuML')
    parser.add_argument('--train', type=str, required=True, 
                        help='Path to training features file (.bin or .txt)')
    parser.add_argument('--test', type=str, required=True,
                        help='Path to test features file (.bin or .txt)')
    parser.add_argument('--output', type=str, default='./output',
                        help='Output directory')
    parser.add_argument('--C', type=float, default=10.0,
                        help='SVM regularization parameter')
    parser.add_argument('--gamma', type=float, default=0.001,
                        help='RBF kernel gamma parameter')
    parser.add_argument('--kernel', type=str, default='rbf',
                        choices=['rbf', 'linear', 'poly', 'sigmoid'],
                        help='SVM kernel type')
    
    args = parser.parse_args()
    
    print("\n")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║     PHASE 4: SVM CLASSIFICATION WITH cuML (GPU)              ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    
    # Load features
    print("\n" + "="*60)
    print("📂 LOADING FEATURES")
    print("="*60)
    
    if args.train.endswith('.bin'):
        X_train, y_train = load_features_binary(args.train)
        X_test, y_test = load_features_binary(args.test)
    else:
        X_train, y_train = load_features_libsvm(args.train)
        X_test, y_test = load_features_libsvm(args.test)
    
    # Train SVM
    predictions, model, accuracy = train_svm_cuml(
        X_train, y_train, X_test, y_test,
        C=args.C, gamma=args.gamma, kernel=args.kernel
    )
    
    # Print classification report
    print_classification_report(predictions, y_test)
    
    # Save results
    print("\n" + "="*60)
    print("💾 SAVING RESULTS")
    print("="*60)
    save_results(args.output, predictions, y_test)
    
    # Final summary
    print("\n" + "="*60)
    print("🎉 COMPLETE!")
    print("="*60)
    print(f"   Test Accuracy: {accuracy:.2f}%")
    print(f"   Output: {args.output}/")
    print("\n   Next: Run visualization")
    print(f"   python visualize.py --predictions {args.output}/predictions.txt \\")
    print(f"                       --labels {args.output}/test_labels.txt \\")
    print(f"                       --output-dir {args.output}")
    print()
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
