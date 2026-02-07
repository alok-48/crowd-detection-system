import torch
import cv2
import numpy as np
from flask import Flask, Response, render_template_string

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
if torch.cuda.is_available():
    model.to('cuda')
model.eval()

# Threshold for alert
ALERT_THRESHOLD = 10

# Threshold for alert
ALERT_THRESHOLD = 5  # for zone

# Define high-risk zone (x, y, w, h)
HIGH_RISK_ZONE = (100, 100, 400, 300)

def detect_people(frame):
    # Perform inference
    results = model(frame)
    
    # Filter detections for 'person' class (class 0)
    detections = results.pred[0]
    person_detections = detections[detections[:, 5] == 0]
    
    # Count people in high-risk zone
    zone_count = 0
    for det in person_detections:
        x1, y1, x2, y2, conf, cls = det
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        zx, zy, zw, zh = HIGH_RISK_ZONE
        if zx <= center_x <= zx + zw and zy <= center_y <= zy + zh:
            zone_count += 1
    
    # Draw bounding boxes
    for det in person_detections:
        x1, y1, x2, y2, conf, cls = det
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f'Person {conf:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw high-risk zone
    zx, zy, zw, zh = HIGH_RISK_ZONE
    cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), (255, 0, 0), 2)
    cv2.putText(frame, 'High-Risk Zone', (zx, zy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    # Check for alert
    alert = zone_count > ALERT_THRESHOLD
    
    # Display counts
    cv2.putText(frame, f'Total People: {len(person_detections)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(frame, f'Zone Count: {zone_count}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    if alert:
        cv2.putText(frame, 'ALERT: High Density in Zone!', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    return frame, len(person_detections), zone_count, alert

def generate_frames():
    cap = cv2.VideoCapture(0)  # Use webcam, or change to video file path
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            frame, total_count, zone_count, alert = detect_people(frame)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

app = Flask(__name__)

@app.route('/')
def index():
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Crowd Detection System</title>
    </head>
    <body>
        <h1>Crowd Detection System</h1>
        <img src="/video_feed" width="640" height="480">
    </body>
    </html>
    ''')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)