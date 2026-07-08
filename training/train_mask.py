from ultralytics import YOLO
import os

# Project root
project_root = r"C:\Users\juman\OneDrive\Desktop\face-mask-emotion-detection"

# Mask dataset YAML
data_yaml = os.path.join(project_root, "datasets", "mask", "data.yaml")

# Load pretrained model
model = YOLO("yolov8n.pt")

# Train mask model
model.train(
    data=data_yaml,
    epochs=30,
    imgsz=640,
    batch=4,
    name="mask_detection",
    project=os.path.join(project_root, "runs")
)

print("Mask training finished successfully!")