import cv2
from ultralytics import YOLO
import numpy as np
from config import Config


class YOLODetector:
    def __init__(self, model_path=Config.MODEL_PATH):
        self.model = None
        self.class_names = []
        self.is_tracking = False
        self.load_model(model_path)

    def load_model(self, model_path):
        """Load a YOLO model"""
        try:
            print(f"Loading model: {model_path}")
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            print(f"Model loaded successfully. Classes: {len(self.class_names)}")
            return True
        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            # Try to download the model
            try:
                print("Attempting to download model...")
                self.model = YOLO(model_path)
                self.class_names = self.model.names
                print("Model downloaded and loaded successfully.")
                return True
            except Exception as e2:
                print(f"Failed to download model: {e2}")
                return False

    def detect(self, frame, tracking=False):
        """Perform object detection on a frame"""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if tracking:
            results = self.model.track(frame,
                                       conf=Config.CONFIDENCE_THRESHOLD,
                                       iou=Config.IOU_THRESHOLD,
                                       persist=True)
        else:
            results = self.model(frame,
                                 conf=Config.CONFIDENCE_THRESHOLD,
                                 iou=Config.IOU_THRESHOLD)

        return results

    def get_detections(self, results):
        """Extract detection information from results"""
        detections = []

        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    detection = {
                        'bbox': box.xyxy[0].cpu().numpy(),
                        'confidence': box.conf[0].cpu().numpy(),
                        'class_id': int(box.cls[0].cpu().numpy()),
                        'class_name': self.class_names[int(box.cls[0].cpu().numpy())],
                        'tracking_id': box.id[0].cpu().numpy() if box.id is not None else None
                    }
                    detections.append(detection)

        return detections

    def get_available_models(self):
        """Return list of available YOLO models"""
        return {
            'nano': 'yolov8n.pt',
            'small': 'yolov8s.pt',
            'medium': 'yolov8m.pt',
            'large': 'yolov8l.pt',
            'xlarge': 'yolov8x.pt'
        }