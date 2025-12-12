#!/usr/bin/env python3
"""
Visualize autoencoder reconstruction to verify model loading.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def load_images_bin(filepath):
    """Load images from binary file."""
    with open(filepath, 'rb') as f:
        n_samples = np.frombuffer(f.read(4), dtype=np.int32)[0]
        images = np.frombuffer(f.read(), dtype=np.float32)
        images = images.reshape(n_samples, 32, 32, 3)
    return images


def plot_reconstruction(original, reconstructed, labels=None, save_path=None, num_show=10):
    """Plot original vs reconstructed images."""
    n = min(num_show, len(original))
    
    # Debug: print pixel value ranges
    print(f"\n📊 Debug - Pixel value ranges:")
    print(f"   Original: min={original.min():.4f}, max={original.max():.4f}, mean={original.mean():.4f}")
    print(f"   Reconstructed: min={reconstructed.min():.4f}, max={reconstructed.max():.4f}, mean={reconstructed.mean():.4f}")
    
    fig, axes = plt.subplots(2, n, figsize=(2*n, 4))
    
    for i in range(n):
        # Original
        axes[0, i].imshow(np.clip(original[i], 0, 1))
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        # Reconstructed
        axes[1, i].imshow(np.clip(reconstructed[i], 0, 1))
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.suptitle('Autoencoder Reconstruction Test\n(Verify model loading)', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Saved reconstruction visualization to: {save_path}")
    
    plt.show()
    
    # Calculate MSE
    mse = np.mean((original[:n] - reconstructed[:n]) ** 2)
    print(f"\n📊 Reconstruction MSE: {mse:.6f}")
    if mse < 0.01:
        print("   ✅ Good reconstruction - model loaded correctly!")
    elif mse < 0.05:
        print("   ⚠️  Moderate reconstruction - check model")
    else:
        print("   ❌ Poor reconstruction - model may not be loaded correctly!")
    
    return mse


def main():
    parser = argparse.ArgumentParser(description='Visualize reconstruction')
    parser.add_argument('--output-dir', '-o', type=str, default='./output',
                        help='Directory containing reconstruction files')
    parser.add_argument('--num', '-n', type=int, default=10,
                        help='Number of images to show')
    args = parser.parse_args()
    
    orig_file = os.path.join(args.output_dir, 'test_original.bin')
    recon_file = os.path.join(args.output_dir, 'test_reconstructed.bin')
    
    if not os.path.exists(orig_file) or not os.path.exists(recon_file):
        print(f"❌ Reconstruction files not found in {args.output_dir}")
        print("   Please run feature extraction first.")
        return 1
    
    print("📂 Loading images...")
    original = load_images_bin(orig_file)
    reconstructed = load_images_bin(recon_file)
    
    print(f"   Original: {original.shape}")
    print(f"   Reconstructed: {reconstructed.shape}")
    
    save_path = os.path.join(args.output_dir, 'reconstruction_test.png')
    plot_reconstruction(original, reconstructed, save_path=save_path, num_show=args.num)
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
