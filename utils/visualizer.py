import cv2
import numpy as np
from config import Config


class Visualizer:
    def __init__(self):
        self.colors = self._generate_colors(80)  # COCO has 80 classes

    def _generate_colors(self, n):
        """Generate distinct colors for each class"""
        return np.random.randint(0, 255, size=(n, 3))

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['bbox'])
            class_id = detection['class_id']
            confidence = detection['confidence']
            class_name = detection['class_name']
            tracking_id = detection.get('tracking_id')

            # Get color for this class
            color = self.colors[class_id].tolist()

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, Config.BBOX_THICKNESS)

            # Prepare label
            if tracking_id is not None:
                label = f"{tracking_id}: {class_name} {confidence:.2f}"
            else:
                label = f"{class_name} {confidence:.2f}"

            # Calculate text background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, Config.TEXT_SIZE, Config.TEXT_THICKNESS
            )

            # Draw text background
            cv2.rectangle(frame, (x1, y1 - text_height - baseline),
                          (x1 + text_width, y1), color, -1)

            # Draw text
            cv2.putText(frame, label, (x1, y1 - baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, Config.TEXT_SIZE,
                        Config.TEXT_COLOR, Config.TEXT_THICKNESS)

        return frame

    def draw_fps(self, frame, fps):
        """Draw FPS counter on frame"""
        fps_text = f"FPS: {fps:.2f}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        return frame

    def draw_stats(self, frame, detections):
        """Draw detection statistics on frame"""
        if detections:
            class_count = {}
            for detection in detections:
                class_name = detection['class_name']
                class_count[class_name] = class_count.get(class_name, 0) + 1

            stats_text = f"Objects: {len(detections)}"
            cv2.putText(frame, stats_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

            # Show top 3 detected classes
            for i, (class_name, count) in enumerate(list(class_count.items())[:3]):
                text = f"{class_name}: {count}"
                cv2.putText(frame, text, (10, 90 + i * 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)

        return frame