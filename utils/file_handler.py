import cv2
import os
from datetime import datetime

from config import Config


class FileHandler:
    def __init__(self, output_dir="output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def setup_video_writer(self, frame_width, frame_height, fps=30):
        """Setup video writer for saving output"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(self.output_dir, f"detection_{timestamp}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        return cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    def save_frame(self, frame, prefix="detection"):
        """Save current frame as image"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(self.output_dir, f"{prefix}_{timestamp}.jpg")
        cv2.imwrite(output_path, frame)
        print(f"Frame saved: {output_path}")
        return output_path

    def get_video_capture(self, source):
        """Get video capture object for different sources"""
        if source == 'webcam':
            cap = cv2.VideoCapture(Config.CAMERA_ID)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, Config.FPS)
        elif source.endswith(('.mp4', '.avi', '.mov')):
            cap = cv2.VideoCapture(source)
        elif source.startswith('rtsp://'):
            cap = cv2.VideoCapture(source)
        else:
            raise ValueError(f"Unsupported source: {source}")

        return cap