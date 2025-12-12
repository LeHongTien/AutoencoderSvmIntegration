# Phase 4: SVM Integration (CUDA/C++)

Phân loại CIFAR-10 sử dụng đặc trưng từ Autoencoder với SVM được tăng tốc bằng GPU (ThunderSVM).

## Cấu trúc thư mục

```
SvmIntegration/
├── src/
│   ├── common.h          # Định nghĩa chung, utilities
│   ├── cifar10.h         # CIFAR-10 loader
│   ├── autoencoder.h     # Encoder (inference only)
│   ├── svm_gpu.cu        # SVM CUDA kernels
│   └── main.cu           # Chương trình chính
├── Makefile              # Build script
├── visualize.py          # Python visualization
├── SVM_Integration_Colab.ipynb  # Notebook hướng dẫn
└── README.md
```

## Pipeline

1. **Feature Extraction**: Sử dụng encoder từ autoencoder đã train (Phase 3)
   - Input: CIFAR-10 images (32×32×3)
   - Output: Latent features (8×8×128 = 8192 dimensions)

2. **SVM Training**: Sử dụng ThunderSVM (GPU-accelerated)
   - Kernel: RBF
   - C: 10, Gamma: 0.001

3. **Visualization**: Python scripts cho confusion matrix, accuracy plots

## Sử dụng trên Google Colab

Xem chi tiết trong file `SVM_Integration_Colab.ipynb`

### Quick Start

```bash
# 1. Build
make colab

# 2. Extract features
./svm_integration extract <cifar_path> <weights_path> ./output

# 3. Train SVM với ThunderSVM
thundersvm-train -s 0 -t 2 -g 0.001 -c 10 ./output/train_features.txt ./output/svm_model.txt

# 4. Predict
thundersvm-predict ./output/test_features.txt ./output/svm_model.txt ./output/predictions.txt

# 5. Visualize
python visualize.py ./output
```

## Thời gian dự kiến (Colab GPU)

| Bước | Thời gian |
|------|-----------|
| Extract train features (50K) | ~5-10 min |
| Extract test features (10K) | ~1-2 min |
| ThunderSVM train | ~2-5 min |
| ThunderSVM predict | ~30 sec |

**Tổng: ~10-20 phút** (nhanh hơn nhiều so với scikit-learn ~60+ phút)

## Yêu cầu

- CUDA 11.0+
- ThunderSVM (`pip install thundersvm`)
- Python 3.8+ với matplotlib, seaborn, sklearn

## So sánh với Python (Phase 4 cũ)

| Phương pháp | Feature Extraction | SVM Training | Tổng |
|-------------|-------------------|--------------|------|
| Python + sklearn | ~15 min | ~60 min | ~75 min |
| C/CUDA + ThunderSVM | ~10 min | ~5 min | ~15 min |
| **Speedup** | **1.5x** | **12x** | **5x** |
