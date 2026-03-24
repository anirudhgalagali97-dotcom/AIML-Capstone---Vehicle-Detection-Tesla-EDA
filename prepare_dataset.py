"""
Dataset Preparation Script for YOLOv8 Training
This script organizes images into YOLO format training structure
"""

import os
import shutil
import random
import zipfile
from pathlib import Path

def prepare_dataset(
    zip_path="Images.zip",
    output_dir="dataset",
    train_ratio=0.8,
    val_ratio=0.2,
    seed=42
):
    """
    Prepare dataset in YOLO format with train/val split.
    
    Args:
        zip_path: Path to the images zip file
        output_dir: Output directory for dataset
        train_ratio: Ratio of training data (default 0.8 = 80%)
        val_ratio: Ratio of validation data (default 0.2 = 20%)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Create output directory structure
    output_dir = Path(output_dir)
    
    # YOLO requires specific folder structure
    dirs = [
        output_dir / "train" / "images",
        output_dir / "train" / "labels",
        output_dir / "val" / "images",
        output_dir / "val" / "labels",
    ]
    
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    # Check if zip file exists
    if not os.path.exists(zip_path):
        print(f"\n⚠️  Error: '{zip_path}' not found!")
        print("\nPlease ensure you have:")
        print("1. Downloaded 'Images.zip' from your dataset")
        print("2. Placed it in the project root directory")
        print("\nFor this script to work with annotations, you also need:")
        print("- A labels folder with .txt files in YOLO format")
        print("- Each label file should contain: class_id x_center y_center width height")
        print("\nExample label format:")
        print("0 0.5 0.5 0.3 0.4  # class_id=0 (vehicle), normalized coords")
        return False
    
    # Extract images
    print(f"\n📦 Extracting images from {zip_path}...")
    extract_dir = output_dir / "temp_images"
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print("✓ Images extracted successfully")
    except Exception as e:
        print(f"Error extracting zip: {e}")
        return False
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(extract_dir.rglob(f"*{ext}")))
        image_files.extend(list(extract_dir.rglob(f"*{ext.upper()}")))
    
    if not image_files:
        print("⚠️  No image files found in the zip!")
        # Check if there's an Images folder directly
        images_folder = extract_dir / "Images"
        if images_folder.exists():
            for ext in image_extensions:
                image_files.extend(list(images_folder.glob(f"*{ext}")))
                image_files.extend(list(images_folder.glob(f"*{ext.upper()}")))
    
    print(f"Found {len(image_files)} images")
    
    if len(image_files) == 0:
        print("\n❌ No images found. Please check your dataset.")
        return False
    
    # Shuffle and split
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    print(f"\n📊 Split Summary:")
    print(f"   Training images: {len(train_images)}")
    print(f"   Validation images: {len(val_images)}")
    
    # Copy images to respective folders
    print("\n📁 Copying images to training folders...")
    
    for img_path in train_images:
        dest = output_dir / "train" / "images" / img_path.name
        shutil.copy2(img_path, dest)
    
    for img_path in val_images:
        dest = output_dir / "val" / "images" / img_path.name
        shutil.copy2(img_path, dest)
    
    # Look for labels in the zip or adjacent folders
    # Check for label files (YOLO .txt format)
    label_dirs = [
        extract_dir / "labels",
        extract_dir / "Annotations",
        extract_dir / "Label",
    ]
    
    labels_found = False
    for label_dir in label_dirs:
        if label_dir.exists():
            print(f"\n📝 Found labels directory: {label_dir.name}")
            # Copy labels to respective folders
            for img_path in train_images:
                label_name = img_path.stem + ".txt"
                label_src = label_dir / label_name
                if label_src.exists():
                    dest = output_dir / "train" / "labels" / label_name
                    shutil.copy2(label_src, dest)
                    labels_found = True
            
            for img_path in val_images:
                label_name = img_path.stem + ".txt"
                label_src = label_dir / label_name
                if label_src.exists():
                    dest = output_dir / "val" / "labels" / label_name
                    shutil.copy2(label_src, dest)
                    labels_found = True
    
    # Clean up temp directory
    shutil.rmtree(extract_dir, ignore_errors=True)
    
    print("\n" + "="*50)
    print("✅ Dataset Preparation Complete!")
    print("="*50)
    print(f"\nDataset structure created at: {output_dir}")
    print(f"\nYou need to manually add label files if not found.")
    print("For YOLO training, each image needs a corresponding .txt file")
    print("in the labels folder with bounding box annotations.")
    
    if not labels_found:
        print("\n⚠️  WARNING: No label files were found!")
        print("\nTo train YOLO, you have several options:")
        print("1. Use a labeling tool like LabelImg or CVAT to create annotations")
        print("2. Use the pre-trained model to generate pseudo-labels")
        print("3. Use a dataset that already has YOLO-format annotations")
    
    return True


def create_sample_labels_from_predictions(image_dir, output_dir, model_name='yolov8n.pt'):
    """
    Use pre-trained model to generate pseudo-labels for training.
    This is useful when you have images but no annotations.
    """
    from ultralytics import YOLO
    
    print("\n🔄 Generating pseudo-labels using pre-trained model...")
    
    model = YOLO(model_name)
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    
    # Create labels directory
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(image_dir.glob(f"*{ext}")))
    
    print(f"Processing {len(image_files)} images...")
    
    for img_path in image_files:
        # Run inference
        results = model(img_path, verbose=False)
        
        # Get boxes in YOLO format
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        with open(label_path, 'w') as f:
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class, x_center, y_center, width, height (normalized)
                        cls = int(box.cls[0])
                        # Only keep vehicle-related classes (cars, trucks, buses, motorcycles)
                        # COCO: 2=car, 3=motorcycle, 5=bus, 7=truck
                        vehicle_classes = [2, 3, 5, 7]
                        
                        if cls in vehicle_classes:
                            # Convert to YOLO format (normalized)
                            x_center, y_center, width, height = box.xywhn[0]
                            f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    print(f"✓ Generated {len(image_files)} label files in {labels_dir}")
    print("\nYou can now use these pseudo-labels to train your custom model.")
    print("Note: Pseudo-labels may not be as accurate as human annotations.")
    
    return labels_dir


if __name__ == "__main__":
    print("="*60)
    print("   YOLOv8 Dataset Preparation Tool")
    print("="*60)
    
    # Option 1: Basic dataset preparation
    prepare_dataset(
        zip_path="Images.zip",
        output_dir="dataset",
        train_ratio=0.8
    )
    
    print("\n" + "="*60)
    print("   To train YOLO, you need:")
    print("   1. Images in dataset/train/images and dataset/val/images")
    print("   2. Labels in dataset/train/labels and dataset/val/labels")
    print("="*60)
