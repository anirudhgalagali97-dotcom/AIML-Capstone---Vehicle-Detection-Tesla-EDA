"""
Model Evaluation Script for YOLOv8
Extracts and visualizes training metrics including mAP50 and Confusion Matrix
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import yaml

# Configuration
CONFIG = {
    # Model paths to evaluate
    'model_path': 'runs/train/vehicle_detection/weights/best.pt',
    'data_yaml': 'data.yaml',
    
    # Evaluation settings
    'imgsz': 640,
    'batch': 16,
    'conf_threshold': 0.001,  # Confidence threshold for detection
    'iou_threshold': 0.6,    # IoU threshold for NMS
    
    # Output settings
    'output_dir': 'evaluation_results',
}


def plot_training_metrics(results_path='runs/train/vehicle_detection'):
    """
    Plot training and validation metrics from the training results.
    
    Extracts and visualizes:
    - mAP50 (Mean Average Precision at IoU=0.5)
    - mAP50-95 (mAP across IoU thresholds 0.5-0.95)
    - Precision, Recall
    - Loss metrics
    """
    print("\n" + "="*60)
    print("   Extracting Training Metrics")
    print("="*60)
    
    results_path = Path(results_path)
    
    # Look for results CSV
    results_csv = results_path / 'results.csv'
    
    if not results_csv.exists():
        print(f"❌ Results file not found: {results_csv}")
        print("   Make sure you have completed training first!")
        return False
    
    # Load results
    df = pd.read_csv(results_csv)
    
    # Clean column names (remove 'metrics/')
    df.columns = [col.replace('metrics/', '').replace('train/', '').replace('val/', '') for col in df.columns]
    
    print("\n📊 Available Metrics:")
    for col in df.columns:
        print(f"   - {col}")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('YOLOv8 Training Metrics', fontsize=16, fontweight='bold')
    
    # Colors
    train_color = '#2ecc71'
    val_color = '#3498db'
    
    # 1. mAP50 (Mean Average Precision at IoU=0.5)
    if 'metrics/mAP50(B)' in df.columns or 'mAP50(B)' in df.columns:
        col = 'mAP50(B)' if 'mAP50(B)' in df.columns else 'metrics/mAP50(B)'
        axes[0, 0].plot(df['epoch'], df[col], color=val_color, linewidth=2, label='mAP50')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('mAP50')
        axes[0, 0].set_title('mAP50 (IoU=0.5)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Add best value annotation
        best_idx = df[col].idxmax()
        best_val = df[col].max()
        axes[0, 0].scatter(df.loc[best_idx, 'epoch'], best_val, color='red', s=100, zorder=5)
        axes[0, 0].annotate(f'Best: {best_val:.4f}', 
                           xy=(df.loc[best_idx, 'epoch'], best_val),
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=10, color='red')
    
    # 2. mAP50-95
    if 'metrics/mAP50-95(B)' in df.columns or 'mAP50-95(B)' in df.columns:
        col = 'mAP50-95(B)' if 'mAP50-95(B)' in df.columns else 'metrics/mAP50-95(B)'
        axes[0, 1].plot(df['epoch'], df[col], color='#9b59b6', linewidth=2, label='mAP50-95')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('mAP50-95')
        axes[0, 1].set_title('mAP50-95 (IoU=0.5:0.95)')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Add best value annotation
        best_idx = df[col].idxmax()
        best_val = df[col].max()
        axes[0, 1].scatter(df.loc[best_idx, 'epoch'], best_val, color='red', s=100, zorder=5)
        axes[0, 1].annotate(f'Best: {best_val:.4f}', 
                           xy=(df.loc[best_idx, 'epoch'], best_val),
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=10, color='red')
    
    # 3. Precision and Recall
    if 'metrics/precision(B)' in df.columns or 'precision(B)' in df.columns:
        prec_col = 'precision(B)' if 'precision(B)' in df.columns else 'metrics/precision(B)'
        rec_col = 'recall(B)' if 'recall(B)' in df.columns else 'metrics/recall(B)'
        
        axes[0, 2].plot(df['epoch'], df[prec_col], color='#e74c3c', linewidth=2, label='Precision')
        if rec_col in df.columns:
            axes[0, 2].plot(df['epoch'], df[rec_col], color='#3498db', linewidth=2, label='Recall')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Score')
        axes[0, 2].set_title('Precision & Recall')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].legend()
    
    # 4. Box Loss
    loss_cols = [col for col in df.columns if 'box_loss' in col]
    if loss_cols:
        for loss_col in loss_cols:
            axes[1, 0].plot(df['epoch'], df[loss_col], linewidth=2, label=loss_col.replace('loss/', '').replace('box_loss', 'Box Loss'))
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Bounding Box Loss')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
    
    # 5. cls Loss (Classification Loss)
    cls_loss_cols = [col for col in df.columns if 'cls_loss' in col]
    if cls_loss_cols:
        for loss_col in cls_loss_cols:
            axes[1, 1].plot(df['epoch'], df[loss_col], linewidth=2, color='#e67e22', label='Cls Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Classification Loss')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    
    # 6. dfl Loss (Distribution Focal Loss)
    dfl_loss_cols = [col for col in df.columns if 'dfl_loss' in col]
    if dfl_loss_cols:
        for loss_col in dfl_loss_cols:
            axes[1, 2].plot(df['epoch'], df[loss_col], linewidth=2, color='#1abc9c', label='DFL Loss')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Loss')
        axes[1, 2].set_title('Distribution Focal Loss')
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].legend()
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_path = output_dir / 'training_metrics.png'
    plt.savefig(metrics_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Training metrics saved to: {metrics_path}")
    plt.close()
    
    # Print summary
    print("\n" + "="*50)
    print("   Training Metrics Summary")
    print("="*50)
    
    summary_data = {}
    if 'mAP50(B)' in df.columns:
        final_mAP50 = df['mAP50(B)'].iloc[-1]
        best_mAP50 = df['mAP50(B)'].max()
        summary_data['mAP50 (Final)'] = f"{final_mAP50:.4f}"
        summary_data['mAP50 (Best)'] = f"{best_mAP50:.4f}"
    
    if 'mAP50-95(B)' in df.columns:
        final_mAP50_95 = df['mAP50-95(B)'].iloc[-1]
        best_mAP50_95 = df['mAP50-95(B)'].max()
        summary_data['mAP50-95 (Final)'] = f"{final_mAP50_95:.4f}"
        summary_data['mAP50-95 (Best)'] = f"{best_mAP50_95:.4f}"
    
    if 'precision(B)' in df.columns:
        summary_data['Precision (Final)'] = f"{df['precision(B)'].iloc[-1]:.4f}"
    
    if 'recall(B)' in df.columns:
        summary_data['Recall (Final)'] = f"{df['recall(B)'].iloc[-1]:.4f}"
    
    for key, value in summary_data.items():
        print(f"   {key}: {value}")
    
    print("="*50)
    
    return True


def plot_confusion_matrix(results_path='runs/train/vehicle_detection'):
    """
    Generate and visualize the confusion matrix from validation results.
    """
    print("\n" + "="*60)
    print("   Generating Confusion Matrix")
    print("="*60)
    
    results_path = Path(results_path)
    
    # Look for confusion matrix CSV
    cm_file = results_path / 'confusion_matrix.csv'
    
    if not cm_file.exists():
        print(f"⚠️  Confusion matrix file not found: {cm_file}")
        print("   This is normal if you haven't run validation yet.")
        
        # Try to generate confusion matrix using the model
        print("\n   Attempting to generate confusion matrix from model...")
        return generate_confusion_matrix_from_model()
    
    # Load confusion matrix
    cm = pd.read_csv(cm_file, index_col=0)
    
    print(f"\n📊 Confusion Matrix Shape: {cm.shape}")
    print(f"   Classes: {list(cm.columns)}")
    
    # Load class names from data.yaml
    data_yaml = Path(CONFIG['data_yaml'])
    class_names = list(range(10))  # Default
    
    if data_yaml.exists():
        with open(data_yaml, 'r') as f:
            data_config = yaml.safe_load(f)
            if 'names' in data_config:
                class_names = [data_config['names'].get(i, f'class_{i}') for i in range(data_config.get('nc', 10))]
    
    # Create confusion matrix plot
    plt.figure(figsize=(12, 10))
    
    # Normalize the confusion matrix
    cm_normalized = cm.values.astype('float')
    if cm_normalized.sum() > 0:
        cm_normalized = cm_normalized / cm_normalized.sum(axis=1, keepdims=True)
    
    # Create heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names[:len(cm.columns)],
                yticklabels=class_names[:len(cm.index)],
                cbar_kws={'label': 'Normalized Percentage'})
    
    plt.title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.tight_layout()
    
    # Save
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cm_path = output_dir / 'confusion_matrix.png'
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Confusion matrix saved to: {cm_path}")
    plt.close()
    
    return True


def generate_confusion_matrix_from_model():
    """
    Generate confusion matrix by running inference on validation set.
    """
    model_path = Path(CONFIG['model_path'])
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Train the model first using train_model.py")
        return False
    
    print(f"\n🔄 Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Run validation
    print("   Running validation to generate confusion matrix...")
    
    try:
        # Get validation results
        results = model.val(
            data=CONFIG['data_yaml'],
            split='val',
            imgsz=CONFIG['imgsz'],
            batch=CONFIG['batch'],
            conf=CONFIG['conf_threshold'],
            iou=CONFIG['iou_threshold'],
            plots=True,
            save_json=True,
        )
        
        print("✅ Validation complete!")
        
        # The confusion matrix should be saved in runs/val/confusion_matrix.png
        cm_path = Path('runs/val/confusion_matrix.png')
        
        if cm_path.exists():
            # Copy to output directory
            output_dir = Path(CONFIG['output_dir'])
            output_dir.mkdir(parents=True, exist_ok=True)
            
            import shutil
            dest_path = output_dir / 'confusion_matrix.png'
            shutil.copy2(cm_path, dest_path)
            print(f"✅ Confusion matrix saved to: {dest_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during validation: {e}")
        return False


def evaluate_model(model_path=None):
    """
    Main evaluation function.
    """
    print("\n" + "="*60)
    print("   YOLOv8 Model Evaluation")
    print("="*60)
    
    # Use custom model path if provided
    if model_path:
        CONFIG['model_path'] = model_path
    
    # Check if model exists
    model_path = Path(CONFIG['model_path'])
    
    if not model_path.exists():
        # Try alternative paths
        alternatives = [
            'runs/train/vehicle_detection/weights/best.pt',
            'runs/train/vehicle_detection/weights/last.pt',
            'yolov8n.pt',  # Fallback to pretrained
        ]
        
        for alt in alternatives:
            if Path(alt).exists():
                CONFIG['model_path'] = alt
                model_path = Path(alt)
                print(f"✅ Using model: {alt}")
                break
        else:
            print("⚠️  No trained model found. Using pre-trained YOLOv8n for visualization.")
            CONFIG['model_path'] = 'yolov8n.pt'
    
    # Run evaluation
    results = []
    
    # 1. Training Metrics
    train_metrics = plot_training_metrics()
    results.append(("Training Metrics", train_metrics))
    
    # 2. Confusion Matrix
    cm_result = plot_confusion_matrix()
    results.append(("Confusion Matrix", cm_result))
    
    # Summary
    print("\n" + "="*60)
    print("   Evaluation Complete!")
    print("="*60)
    
    output_dir = Path(CONFIG['output_dir'])
    print(f"\n📁 Results saved to: {output_dir}")
    print("\nGenerated files:")
    for f in output_dir.glob('*'):
        print(f"   - {f.name}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv8 Model Evaluation')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights (default: best.pt)')
    parser.add_argument('--results', type=str, default='runs/train/vehicle_detection',
                       help='Path to training results directory')
    
    args = parser.parse_args()
    
    evaluate_model(model_path=args.model)
