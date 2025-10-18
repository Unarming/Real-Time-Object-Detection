import cv2
import time
import argparse
import signal
import sys
from detector import YOLODetector
from utils.visualizer import Visualizer
from utils.file_handler import FileHandler
from config import Config


class RealTimeObjectDetectionApp:
    def __init__(self):
        self.detector = YOLODetector()
        self.visualizer = Visualizer()
        self.file_handler = FileHandler()
        self.is_recording = False
        self.video_writer = None
        self.running = True

        # Setup signal handler for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

    def signal_handler(self, signum, frame):
        """Handle interrupt signals gracefully"""
        print(f"\nReceived signal {signum}. Shutting down gracefully...")
        self.running = False

    def cleanup(self):
        """Clean up resources"""
        print("Cleaning up resources...")
        if self.video_writer:
            self.video_writer.release()
            print("Video writer released.")
        cv2.destroyAllWindows()
        print("Cleanup completed.")

    def process_source(self, source='webcam', tracking=False):
        """Process video source (webcam, video file, RTSP)"""
        cap = None
        try:
            cap = self.file_handler.get_video_capture(source)

            if not cap.isOpened():
                print(f"Error: Could not open source {source}")
                return False

            print(f"Processing source: {source}")
            print("Press 'q' to quit, 's' to save frame, 'r' to toggle recording")
            print("Press Ctrl+C to exit gracefully")

            prev_time = 0
            fps = 0
            self.running = True

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream or failed to read frame.")
                    break

                # Calculate FPS
                current_time = time.time()
                fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
                prev_time = current_time

                # Perform detection
                results = self.detector.detect(frame, tracking=tracking)
                detections = self.detector.get_detections(results)

                # Visualize results
                frame = self.visualizer.draw_detections(frame, detections)
                frame = self.visualizer.draw_fps(frame, fps)
                frame = self.visualizer.draw_stats(frame, detections)

                # Handle recording
                if self.is_recording and self.video_writer is not None:
                    self.video_writer.write(frame)
                    cv2.putText(frame, "REC", (frame.shape[1] - 80, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Display frame
                cv2.imshow('Real-Time Object Detection', frame)

                # Handle key presses (non-blocking)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("Quit key pressed.")
                    break
                elif key == ord('s'):
                    saved_path = self.file_handler.save_frame(frame)
                    if saved_path:
                        print(f"Frame saved to: {saved_path}")
                elif key == ord('r'):
                    self.toggle_recording(frame.shape[1], frame.shape[0])
                elif key == ord('c'):
                    # Change confidence threshold
                    new_conf = (Config.CONFIDENCE_THRESHOLD + 0.1) % 1.0
                    if new_conf < 0.3:
                        new_conf = 0.3
                    Config.update_confidence(new_conf)
                    print(f"Confidence threshold updated to: {new_conf:.2f}")

            return True

        except KeyboardInterrupt:
            print("\nInterrupted by user. Shutting down gracefully...")
            return True
        except Exception as e:
            print(f"Error processing source: {e}")
            return False
        finally:
            # Always cleanup, even if there's an error
            if cap:
                cap.release()
            self.cleanup()

    def toggle_recording(self, frame_width, frame_height):
        """Toggle video recording"""
        if not self.is_recording:
            self.video_writer = self.file_handler.setup_video_writer(
                frame_width, frame_height
            )
            self.is_recording = True
            print("Recording started...")
        else:
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            self.is_recording = False
            print("Recording stopped.")

    def process_image(self, image_path):
        """Process a single image"""
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                print(f"Error: Could not load image {image_path}")
                return False

            print(f"Processing image: {image_path}")

            results = self.detector.detect(frame)
            detections = self.detector.get_detections(results)

            frame = self.visualizer.draw_detections(frame, detections)
            frame = self.visualizer.draw_stats(frame, detections)

            output_path = self.file_handler.save_frame(frame, "result")

            # Resize image if too large for display
            height, width = frame.shape[:2]
            if width > 1200 or height > 800:
                scale = min(1200 / width, 800 / height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                display_frame = cv2.resize(frame, (new_width, new_height))
            else:
                display_frame = frame

            cv2.imshow('Object Detection Result', display_frame)
            print(f"Result saved to: {output_path}")
            print("Press any key to close...")
            cv2.waitKey(0)

            return True

        except Exception as e:
            print(f"Error processing image: {e}")
            return False
        finally:
            cv2.destroyAllWindows()



parser = argparse.ArgumentParser(description='Real-Time Object Detection with YOLO')
parser.add_argument('--source', type=str, default='webcam',help='Input source (webcam, video path, RTSP URL)')
parser.add_argument('--image', type=str,help='Process a single image')
parser.add_argument('--tracking', action='store_true',help='Enable object tracking')
parser.add_argument('--confidence', type=float, default=0.5,help='Confidence threshold (0.1-1.0)')
parser.add_argument('--model', type=str, default='yolov8n.pt',help='YOLO model to use (yolov8n.pt, yolov8s.pt, etc.)')

args = parser.parse_args()

# Update configuration
Config.update_confidence(args.confidence)

app = RealTimeObjectDetectionApp()

# Load specified model
if not app.detector.load_model(args.model):
    print(f"Failed to load model: {args.model}")


success = False
try:
    if args.image:
        success = app.process_image(args.image)
    else:
        success = app.process_source(args.source, args.tracking)

    if success:
        print("Application completed successfully.")
    else:
        print("Application completed with errors.")

except KeyboardInterrupt:
    print("\nApplication interrupted by user.")
except Exception as e:
    print(f"Unexpected error: {e}")
finally:
    app.cleanup()

