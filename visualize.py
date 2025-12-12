"""
Visualization utilities for Phase 4: SVM Integration

Functions for:
- Confusion matrix
- Per-class accuracy
- Sample predictions
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def load_predictions(pred_file, label_file=None):
    """
    Load predictions from ThunderSVM output file.
    
    Args:
        pred_file: Path to predictions file (one label per line)
        label_file: Path to test labels file (libsvm format)
    
    Returns:
        predictions, labels (as numpy arrays)
    """
    # Load predictions
    predictions = []
    with open(pred_file, 'r') as f:
        for line in f:
            predictions.append(int(float(line.strip())))
    predictions = np.array(predictions)
    
    # Load labels if provided
    labels = None
    if label_file:
        labels = []
        with open(label_file, 'r') as f:
            for line in f:
                # First value is the label in libsvm format
                label = int(float(line.strip().split()[0]))
                labels.append(label)
        labels = np.array(labels)
    
    return predictions, labels


def plot_confusion_matrix(predictions, labels, save_path=None):
    """
    Plot confusion matrix.
    """
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CIFAR10_CLASSES,
                yticklabels=CIFAR10_CLASSES)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('SVM Classification - Confusion Matrix', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_per_class_accuracy(predictions, labels, save_path=None):
    """
    Plot per-class accuracy bar chart.
    """
    cm = confusion_matrix(labels, predictions)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(CIFAR10_CLASSES, per_class_acc, color='steelblue', edgecolor='black')
    
    # Add value labels
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('SVM Classification - Per-Class Accuracy', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def print_classification_report(predictions, labels):
    """
    Print detailed classification report.
    """
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(labels, predictions, target_names=CIFAR10_CLASSES))
    
    # Overall accuracy
    accuracy = (predictions == labels).mean() * 100
    print(f"\nOverall Accuracy: {accuracy:.2f}%")
    print("="*60)


def visualize_results(output_dir):
    """
    Load and visualize all results from output directory.
    
    Expected files:
    - predictions.txt: ThunderSVM predictions
    - test_features.txt: Test features in libsvm format (contains labels)
    """
    pred_file = os.path.join(output_dir, 'predictions.txt')
    test_file = os.path.join(output_dir, 'test_features.txt')
    
    if not os.path.exists(pred_file):
        print(f"Error: {pred_file} not found!")
        print("Please run ThunderSVM prediction first:")
        print(f"  thundersvm-predict {test_file} <model_file> {pred_file}")
        return
    
    print(f"Loading predictions from: {pred_file}")
    predictions, labels = load_predictions(pred_file, test_file)
    
    print(f"  Predictions: {len(predictions)}")
    print(f"  Labels: {len(labels) if labels is not None else 'N/A'}")
    
    if labels is not None:
        # Print report
        print_classification_report(predictions, labels)
        
        # Plot confusion matrix
        plot_confusion_matrix(predictions, labels, 
                            os.path.join(output_dir, 'confusion_matrix.png'))
        
        # Plot per-class accuracy
        plot_per_class_accuracy(predictions, labels,
                               os.path.join(output_dir, 'per_class_accuracy.png'))


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize SVM classification results')
    parser.add_argument('--predictions', '-p', type=str, help='Path to predictions file')
    parser.add_argument('--labels', '-l', type=str, help='Path to labels file')
    parser.add_argument('--output-dir', '-o', type=str, default='./output', help='Output directory for plots')
    parser.add_argument('output_dir_positional', nargs='?', type=str, help='Output directory (positional)')
    
    args = parser.parse_args()
    
    # Support both old and new interface
    if args.predictions and args.labels:
        # New interface: explicit predictions and labels files
        os.makedirs(args.output_dir, exist_ok=True)
        
        print(f"Loading predictions from: {args.predictions}")
        print(f"Loading labels from: {args.labels}")
        
        predictions, _ = load_predictions(args.predictions)
        labels = []
        with open(args.labels, 'r') as f:
            for line in f:
                labels.append(int(float(line.strip())))
        labels = np.array(labels)
        
        print(f"  Predictions: {len(predictions)}")
        print(f"  Labels: {len(labels)}")
        
        # Print report
        print_classification_report(predictions, labels)
        
        # Plot confusion matrix
        plot_confusion_matrix(predictions, labels, 
                            os.path.join(args.output_dir, 'confusion_matrix.png'))
        
        # Plot per-class accuracy
        plot_per_class_accuracy(predictions, labels,
                               os.path.join(args.output_dir, 'per_class_accuracy.png'))
    elif args.output_dir_positional or args.output_dir:
        # Old interface: output directory
        output_dir = args.output_dir_positional or args.output_dir
        visualize_results(output_dir)
    else:
        parser.print_help()
        sys.exit(1)
