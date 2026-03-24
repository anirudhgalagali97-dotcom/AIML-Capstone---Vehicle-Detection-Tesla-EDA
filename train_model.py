"""
YOLOv8 Custom Training Pipeline
This script trains a YOLOv8 model on custom vehicle detection data
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml

# Configuration
CONFIG = {
    # Model configuration
    'model_name': 'yolov8n.pt',  # Options: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
    
    # Data configuration
    'data_yaml': 'data.yaml',
    
    # Training hyperparameters
    'epochs': 50,           # Number of training epochs
    'imgsz': 640,          # Image size (higher = better accuracy but slower)
    'batch': 16,           # Batch size (reduce if GPU memory is low)
    'patience': 10,        # Early stopping patience
    
    # Optimizer settings
    'optimizer': 'AdamW',  # Options: SGD, Adam, AdamW
    'lr0': 0.001,          # Initial learning rate
    'lrf': 0.01,           # Final learning rate factor
    'momentum': 0.937,     # SGD momentum
    'weight_decay': 0.0005,# Optimizer weight decay
    
    # Augmentation (data augmentation helps generalization)
    'hsv_h': 0.015,        # HSV-Hue augmentation
    'hsv_s': 0.7,          # HSV-Saturation augmentation  
    'hsv_v': 0.4,          # HSV-Value augmentation
    'degrees': 0.0,        # Rotation
    'translate': 0.1,      # Translation
    'scale': 0.5,          # Scale
    'shear': 0.0,          # Shear
    'perspective': 0.0,    # Perspective
    'flipud': 0.0,         # Flip up-down
    'fliplr': 0.5,         # Flip left-right
    'mosaic': 1.0,         # Mosaic augmentation
    'mixup': 0.0,          # MixUp augmentation
    'copy_paste': 0.0,     # Copy-paste augmentation
    
    # Output settings
    'project': 'runs/train',
    'name': 'vehicle_detection',
    'exist_ok': False,     # Overwrite existing results
    'pretrained': True,   # Use pretrained weights
    
    # Device settings
    'device': '',          # Empty = auto-detect (GPU if available)
    'workers': 8,          # Number of worker threads
    'verbose': True,       # Verbose output
}


def check_gpu():
    """Check GPU availability and print info"""
    print("\n" + "="*50)
    print("   GPU/Environment Check")
    print("="*50)
    
    if torch.cuda.is_available():
        print(f"✅ CUDA is available!")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  CUDA not available. Training will run on CPU (much slower)")
        print("   For GPU training, install PyTorch with CUDA support")
    
    print(f"   PyTorch Version: {torch.__version__}")
    print(f"   Ultralytics Version: (checking...)")
    print("="*50 + "\n")


def verify_dataset():
    """Verify dataset structure before training"""
    print("\n" + "="*50)
    print("   Dataset Verification")
    print("="*50)
    
    data_yaml = Path(CONFIG['data_yaml'])
    if not data_yaml.exists():
        print(f"❌ Error: {CONFIG['data_yaml']} not found!")
        return False
    
    # Load and display YAML content
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"📁 Dataset path: {data_config.get('path', 'Not specified')}")
    print(f"📊 Number of classes: {data_config.get('nc', 'Not specified')}")
    print(f"🏷️  Classes: {data_config.get('names', 'Not specified')}")
    
    # Check if train/val folders exist
    dataset_path = Path(data_config.get('path', 'dataset'))
    train_images = dataset_path / 'train' / 'images'
    val_images = dataset_path / 'val' / 'images'
    
    train_count = len(list(train_images.glob('*'))) if train_images.exists() else 0
    val_count = len(list(val_images.glob('*'))) if val_images.exists() else 0
    
    print(f"\n📷 Training images: {train_count}")
    print(f"📷 Validation images: {val_count}")
    
    if train_count == 0:
        print("\n❌ Error: No training images found!")
        print("   Run prepare_dataset.py first to set up your data")
        return False
    
    if val_count == 0:
        print("\n❌ Error: No validation images found!")
        return False
    
    # Check for labels
    train_labels = dataset_path / 'train' / 'labels'
    val_labels = dataset_path / 'val' / 'labels'
    
    train_labels_count = len(list(train_labels.glob('*.txt'))) if train_labels.exists() else 0
    val_labels_count = len(list(val_labels.glob('*.txt'))) if val_labels.exists() else 0
    
    print(f"📝 Training labels: {train_labels_count}")
    print(f"📝 Validation labels: {val_labels_count}")
    
    if train_labels_count == 0:
        print("\n⚠️  WARNING: No training labels found!")
        print("   You need bounding box annotations to train the model.")
        print("   Use prepare_dataset.py to generate pseudo-labels or")
        print("   manually annotate your images using LabelImg or CVAT")
        return False
    
    print("\n✅ Dataset verification passed!")
    print("="*50 + "\n")
    return True


def train_model():
    """Main training function"""
    print("\n" + "="*60)
    print("   YOLOv8 Custom Training Pipeline")
    print("="*60)
    
    # Check GPU
    check_gpu()
    
    # Verify dataset
    if not verify_dataset():
        print("\n❌ Training aborted: Dataset issues detected")
        return None
    
    # Load model
    print(f"\n🔄 Loading model: {CONFIG['model_name']}")
    model = YOLO(CONFIG['model_name'])
    print("✅ Model loaded successfully")
    
    # Display model info
    print(f"\n📋 Training Configuration:")
    for key, value in CONFIG.items():
        if not key.startswith('_'):
            print(f"   {key}: {value}")
    
    # Start training
    print("\n" + "="*50)
    print("   Starting Training...")
    print("="*50 + "\n")
    
    try:
        results = model.train(
            data=CONFIG['data_yaml'],
            epochs=CONFIG['epochs'],
            imgsz=CONFIG['imgsz'],
            batch=CONFIG['batch'],
            patience=CONFIG['patience'],
            optimizer=CONFIG['optimizer'],
            lr0=CONFIG['lr0'],
            lrf=CONFIG['lrf'],
            momentum=CONFIG['momentum'],
            weight_decay=CONFIG['weight_decay'],
            hsv_h=CONFIG['hsv_h'],
            hsv_s=CONFIG['hsv_s'],
            hsv_v=CONFIG['hsv_v'],
            degrees=CONFIG['degrees'],
            translate=CONFIG['translate'],
            scale=CONFIG['scale'],
            shear=CONFIG['shear'],
            perspective=CONFIG['perspective'],
            flipud=CONFIG['flipud'],
            fliplr=CONFIG['fliplr'],
            mosaic=CONFIG['mosaic'],
            mixup=CONFIG['mixup'],
            copy_paste=CONFIG['copy_paste'],
            project=CONFIG['project'],
            name=CONFIG['name'],
            exist_ok=CONFIG['exist_ok'],
            pretrained=CONFIG['pretrained'],
            device=CONFIG['device'],
            workers=CONFIG['workers'],
            verbose=CONFIG['verbose'],
        )
        
        print("\n" + "="*50)
        print("   ✅ Training Complete!")
        print("="*50)
        
        # Save location info
        save_dir = Path(CONFIG['project']) / CONFIG['name']
        print(f"\n📁 Model saved to: {save_dir}/weights/")
        print(f"   Best model: {save_dir}/weights/best.pt")
        print(f"   Last model: {save_dir}/weights/last.pt")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        print("\nCommon issues:")
        print("1. Out of memory - reduce batch size")
        print("2. No labels found - check dataset/labels folder")
        print("3. Invalid data.yaml - verify paths are correct")
        return None


def resume_training(checkpoint_path):
    """Resume training from a checkpoint"""
    print(f"\n🔄 Resuming training from: {checkpoint_path}")
    
    try:
        model = YOLO(checkpoint_path)
        results = model.train(
            data=CONFIG['data_yaml'],
            epochs=CONFIG['epochs'],
            resume=True,
        )
        return results
    except Exception as e:
        print(f"❌ Failed to resume training: {e}")
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv8 Training Pipeline')
    parser.add_argument('--resume', type=str, default=None, 
                       help='Path to checkpoint to resume training')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--model', type=str, default=None,
                       help='Model to use (yolov8n.pt, yolov8s.pt, etc.)')
    
    args = parser.parse_args()
    
    # Override config with CLI args
    if args.epochs:
        CONFIG['epochs'] = args.epochs
    if args.batch:
        CONFIG['batch'] = args.batch
    if args.model:
        CONFIG['model_name'] = args.model
    
    if args.resume:
        resume_training(args.resume)
    else:
        train_model()
