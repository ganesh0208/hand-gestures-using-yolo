"""
YOLO Gesture Model Training Script.

Fine-tunes YOLOv8-nano on a custom hand gesture dataset.
Run this after collecting data with scripts/collect_data.py.
"""

import os
import argparse
from pathlib import Path


def create_dataset_yaml(data_dir: str, classes: list, output_path: str):
    """Create the dataset YAML file required by YOLO training."""
    yaml_content = f"""# Hand Gesture Dataset
path: {os.path.abspath(data_dir)}
train: images/train
val: images/val

# Classes
names:
"""
    for i, cls in enumerate(classes):
        yaml_content += f"  {i}: {cls}\n"

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"[TRAIN] Dataset YAML created: {output_path}")
    return output_path


def train(
    data_yaml: str,
    model_base: str = "yolov8n.pt",
    epochs: int = 50,
    batch_size: int = 16,
    img_size: int = 640,
    output_dir: str = "runs/gesture_train",
    device: str = "cpu"
):
    """
    Fine-tune YOLOv8 on the gesture dataset.

    Args:
        data_yaml: Path to dataset YAML file
        model_base: Base model to fine-tune from
        epochs: Number of training epochs
        batch_size: Training batch size
        img_size: Training image size
        output_dir: Directory to save training results
        device: 'cpu' or 'cuda:0' for GPU
    """
    from ultralytics import YOLO

    print(f"[TRAIN] Loading base model: {model_base}")
    model = YOLO(model_base)

    print(f"[TRAIN] Starting training for {epochs} epochs...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        project=output_dir,
        name="gesture_model",
        patience=10,           # Early stopping
        save=True,
        plots=True,
        verbose=True
    )

    # Copy best model to weights directory
    best_model = os.path.join(output_dir, "gesture_model", "weights", "best.pt")
    target_path = os.path.join("models", "yolo", "weights", "gesture_yolov8n.pt")

    if os.path.exists(best_model):
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        import shutil
        shutil.copy2(best_model, target_path)
        print(f"[TRAIN] Best model saved to: {target_path}")

    print("[TRAIN] Training complete!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 gesture model")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda:0)")
    args = parser.parse_args()

    # Gesture classes
    classes = [
        "open_palm", "fist", "point", "thumbs_up", "thumbs_down",
        "peace", "ok_sign", "three_fingers"
    ]

    # Create dataset YAML
    data_yaml = create_dataset_yaml(
        args.data_dir, classes,
        os.path.join(args.data_dir, "gesture_dataset.yaml")
    )

    # Train
    train(
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
