# Crowd Detection System

A real-time crowd detection system using YOLOv5 to identify and count people in surveillance footage with high precision. Implements density-based alerts to trigger warnings in high-risk zones, enhancing public safety monitoring capabilities.

## Features

- Real-time person detection using YOLOv5
- People counting
- Density-based alerts (alerts when people count exceeds threshold)
- Web interface via Flask
- GPU acceleration support with CUDA

## Technologies Used

- Python
- OpenCV
- YOLOv5
- Flask
- PyTorch
- CUDA (optional)
- NumPy
- Matplotlib

## Installation

1. Clone the repository:
   ```
   git clone <repo-url>
   cd crowd-detection-system
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the application:
   ```
   python crowd_detection.py
   ```

4. Open your browser and go to `http://127.0.0.1:5000/`

## Usage

The system uses your webcam by default. To use a video file, modify the `cv2.VideoCapture(0)` in `crowd_detection.py` to `cv2.VideoCapture('path/to/video.mp4')`.

The web interface displays the live feed with bounding boxes around detected people, the current count, and alerts when the count exceeds the threshold.

## Configuration

- Alert threshold can be adjusted by changing `ALERT_THRESHOLD` in `crowd_detection.py`
- Model can be changed by modifying the model loading line

## License

MIT License