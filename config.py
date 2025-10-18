class Config:
    # Model settings
    MODEL_PATH = "yolov8n.pt"
    CONFIDENCE_THRESHOLD = 0.5
    IOU_THRESHOLD = 0.45

    # Video settings
    CAMERA_ID = 0  # 0 for default webcam
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    FPS = 30

    # Visualization settings
    BBOX_COLOR = (0, 255, 0)  # Green
    TEXT_COLOR = (255, 255, 255)  # White
    BBOX_THICKNESS = 2
    TEXT_SIZE = 0.7
    TEXT_THICKNESS = 2

    # Supported sources
    SUPPORTED_SOURCES = ['webcam', 'video', 'image', 'rtsp']

    @classmethod
    def update_confidence(cls, new_confidence):
        cls.CONFIDENCE_THRESHOLD = max(0.1, min(1.0, new_confidence))