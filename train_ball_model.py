import os
import cv2
import time
import csv
from datetime import datetime
from ultralytics import YOLO

# 1. Setup folders and log files
LOG_DIR = "inspection_logs"
SNAPSHOT_DIR = os.path.join(LOG_DIR, "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

CSV_PATH = os.path.join(LOG_DIR, "quality_report.csv")
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Category", "Confidence", "Snapshot_Path"])

# 2. Load fine-tuned YOLO model
model = YOLO('runs/detect/train-4/weights/best.pt')

# 3. Counters for live UI (supporting both 'colour_defect' and 'color_defect')
stats = {
    "correct": 0,
    "colour_defect": 0,
    "color_defect": 0,
    "shape_defect": 0,
    "total": 0
}

def log_detection(class_name, confidence, frame):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    snapshot_filename = f"{timestamp}_{class_name}.jpg"
    snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_filename)
    
    cv2.imwrite(snapshot_path, frame)
    
    with open(CSV_PATH, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, class_name, f"{confidence:.1f}%", snapshot_path])
        
    print(f"[LOG SAVED] Recorded {class_name.upper()} to {CSV_PATH}")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_trigger_time = 0
COOLDOWN_SECONDS = 2.0

print("Starting Software Inspection Dashboard...")
print("Press 'q' on the feed window to quit.\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    current_time = time.time()
    annotated_frame = frame.copy()

    for r in results:
        annotated_frame = r.plot()
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0]) * 100

            if confidence > 60 and (current_time - last_trigger_time > COOLDOWN_SECONDS):
                stats["total"] += 1
                if class_name in stats:
                    stats[class_name] += 1
                
                log_detection(class_name, confidence, frame)
                last_trigger_time = current_time

    # Total color defects combined
    color_total = stats["colour_defect"] + stats["color_defect"]

    # --- Draw On-Screen Dashboard Overlay ---
    cv2.rectangle(annotated_frame, (10, 10), (320, 140), (0, 0, 0), -1)
    cv2.putText(annotated_frame, f"TOTAL INSPECTED: {stats['total']}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Approved (Correct): {stats['correct']}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(annotated_frame, f"Color Defects: {color_total}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(annotated_frame, f"Shape Defects: {stats['shape_defect']}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.imshow("Conveyor Inspection Station", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()