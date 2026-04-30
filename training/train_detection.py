from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset_detection/data.yaml",
    epochs=20,
    imgsz=416,
    batch=8
)