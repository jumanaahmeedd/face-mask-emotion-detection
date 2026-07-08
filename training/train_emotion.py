from ultralytics import YOLO
import os

project_root = r"C:\Users\juman\OneDrive\Desktop\face-mask-emotion-detection"

data_yaml = os.path.join(project_root, "datasets", "emotions", "data.yaml")

model = YOLO("yolov8n.pt")

model.train(
    data=data_yaml,
    epochs=50,
    imgsz=640,
    batch=4,
    name="emotion_detection",
    project=os.path.join(project_root, "runs")
)

print("Emotion training finished successfully!")