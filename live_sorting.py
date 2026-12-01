import os
import time
import datetime
import threading
import cv2
import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports
from ultralytics import YOLO

# ==========================================
# 1. HARDWARE & SERIAL AUTO-DETECTION
# ==========================================
def find_arduino_port():
    """Detects Arduino Uno plugged into the laptop."""
    ports = serial.tools.list_ports.comports()
    for p in ports:
        port_name = p.device
        description = p.description.lower()
        if "usbmodem" in port_name or "usbserial" in port_name or "arduino" in description:
            return port_name
    return "/dev/cu.usbmodem101"

TARGET_PORT = find_arduino_port()
BAUD_RATE = 115200

arduino = None
try:
    arduino = serial.Serial(TARGET_PORT, BAUD_RATE, timeout=0.1)
    time.sleep(2)
    print(f"✅ [HARDWARE] Connected to Arduino Uno on {TARGET_PORT}")
except Exception as e:
    print(f"⚠️ [HARDWARE] Could not connect to {TARGET_PORT}: {e}")
    print("ℹ️ [HARDWARE] Running in SIMULATION MODE.")

# Travel delays from camera to sorting gates (seconds)
TRANSIT_DELAY_GATE_1 = 1.4  # Color defect diverter
TRANSIT_DELAY_GATE_2 = 2.1  # Shape defect diverter

def actuate_sorting_arm(category: str):
    """Triggers Arduino diverter gates in a background thread."""
    def _worker():
        cat = category.upper()
        if "COLOR" in cat:
            time.sleep(TRANSIT_DELAY_GATE_1)
            if arduino:
                try:
                    arduino.write(b'C')
                except Exception as err:
                    print(f"⚠️ [SERIAL ERR] Failed writing 'C': {err}")
            print("⚙️ [ACTUATOR] Triggered Gate 1 (Color Defect -> 45°)")

        elif "SHAPE" in cat:
            time.sleep(TRANSIT_DELAY_GATE_2)
            if arduino:
                try:
                    arduino.write(b'S')
                except Exception as err:
                    print(f"⚠️ [SERIAL ERR] Failed writing 'S': {err}")
            print("⚙️ [ACTUATOR] Triggered Gate 2 (Shape Defect -> 45°)")

        else:
            if arduino:
                try:
                    arduino.write(b'A')
                except Exception as err:
                    print(f"⚠️ [SERIAL ERR] Failed writing 'A': {err}")
            print("⚙️ [ACTUATOR] Approved Item (Pass-through)")

    threading.Thread(target=_worker, daemon=True).start()

# ==========================================
# 2. LOGGING & DIRECTORIES SETUP
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(BASE_DIR, "inspection_logs")
CAPTURES_DIR = os.path.join(LOGS_DIR, "captures")
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(CAPTURES_DIR, exist_ok=True)

CSV_FILE = os.path.join(LOGS_DIR, "quality_report.csv")
if not os.path.exists(CSV_FILE):
    df_init = pd.DataFrame(columns=[
        "Timestamp", "Item_ID", "Classification", 
        "Confidence", "Solidity", "Aspect_Ratio", "Color_StdDev", "Image_Path"
    ])
    df_init.to_csv(CSV_FILE, index=False)

def log_inspection_record(item_id, classification, confidence, solidity, ar, color_std, img_path):
    record = {
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Item_ID": item_id,
        "Classification": classification,
        "Confidence": f"{confidence:.2f}",
        "Solidity": f"{solidity:.2f}",
        "Aspect_Ratio": f"{ar:.2f}",
        "Color_StdDev": f"{color_std:.2f}",
        "Image_Path": img_path
    }
    df = pd.DataFrame([record])
    df.to_csv(CSV_FILE, mode='a', header=not os.path.exists(CSV_FILE), index=False)

# ==========================================
# 3. YOLO MODEL INITIALIZATION
# ==========================================
MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "train-4", "weights", "best.pt")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "yolov8n.pt"
    print(f"⚠️ [MODEL] Custom weights not found. Falling back to {MODEL_PATH}")

print(f"🧠 [MODEL] Loading YOLO model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# ==========================================
# 4. CAMERA INITIALIZATION
# ==========================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Checking camera index 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ [CAMERA] No active camera found. Exiting.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("🎥 [CAMERA] Live Inspection Dashboard running. Press 'q' to quit.")

item_counter = 0
cooldown_tracker = 0
COOLDOWN_PERIOD = 2.0  # Seconds between physical sort triggers

# ==========================================
# 5. MAIN INSPECTION LOOP
# ==========================================
try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        current_time = time.time()
        display_frame = frame.copy()

        # Run inference
        results = model(frame, verbose=False)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label_name = model.names[cls_id].upper()

                if conf > 0.40:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    roi = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]

                    solidity = 1.0
                    aspect_ratio = 1.0
                    color_std = 0.0

                    if roi.size > 0:
                        # ------------------------------------
                        # A. GEOMETRY / SHAPE ANALYSIS
                        # ------------------------------------
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                        # Invert if the foreground ball ended up darker than background
                        if np.mean(thresh[0, :]) > 127 or np.mean(thresh[-1, :]) > 127:
                            thresh = cv2.bitwise_not(thresh)

                        # Clean noise
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

                        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        roi_area = roi.shape[0] * roi.shape[1]
                        valid_contours = [c for c in contours if cv2.contourArea(c) > (0.12 * roi_area)]

                        if valid_contours:
                            c = max(valid_contours, key=cv2.contourArea)
                            area = cv2.contourArea(c)
                            hull = cv2.convexHull(c)
                            hull_area = cv2.contourArea(hull)

                            if hull_area > 0:
                                solidity = float(area) / hull_area

                            _, _, w_box, h_box = cv2.boundingRect(c)
                            if h_box > 0:
                                aspect_ratio = float(w_box) / h_box

                        # ------------------------------------
                        # B. COLOR VARIATION / DEFECT CHECK
                        # ------------------------------------
                        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        # Check variation across Hue & Saturation (detects off-color stains, spots, patches)
                        h_channel = hsv[:, :, 0]
                        s_channel = hsv[:, :, 1]
                        color_std = float(np.std(h_channel[s_channel > 50])) if np.any(s_channel > 50) else 0.0

                    # ----------------------------------------
                    # C. CALIBRATED TRI-CATEGORY CLASSIFICATION
                    # ----------------------------------------
                    final_classification = label_name

                    # 1. Check for Shape Defect (torn, cut, flat, or oval)
                    # Normal balls have solidity >= 0.82 and AR between 0.80 and 1.25
                    if "SHAPE" in label_name:
                        final_classification = "SHAPE_DEFECT"
                    elif solidity < 0.82 or not (0.78 <= aspect_ratio <= 1.28):
                        final_classification = "SHAPE_DEFECT"

                    # 2. Check for Color Defect (if not broken in shape)
                    elif "COLOR" in label_name or "COLOUR" in label_name:
                        final_classification = "COLOR_DEFECT"
                    elif color_std > 28.0:  # High hue variation indicates uneven color/stain
                        final_classification = "COLOR_DEFECT"

                    # 3. Approved / Correct
                    else:
                        final_classification = "CORRECT"

                    # ----------------------------------------
                    # D. VISUAL BOUNDING BOX OVERLAYS
                    # ----------------------------------------
                    if final_classification == "SHAPE_DEFECT":
                        box_color = (0, 0, 255)      # Red for shape defect
                    elif final_classification == "COLOR_DEFECT":
                        box_color = (255, 165, 0)    # Orange/Cyan for color defect
                    else:
                        box_color = (0, 255, 0)      # Green for correct

                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(display_frame, f"{final_classification} ({conf:.2f})", 
                                (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 
                                0.6, box_color, 2)

                    # ----------------------------------------
                    # E. TRIGGER SORTING ACTUATOR ON COOLDOWN
                    # ----------------------------------------
                    if (current_time - cooldown_tracker) > COOLDOWN_PERIOD:
                        item_counter += 1
                        cooldown_tracker = current_time

                        print(f"[{item_counter}] [AI ANALYSIS] Category: {final_classification} | Solidity: {solidity:.2f} | AR: {aspect_ratio:.2f} | ColorStd: {color_std:.1f}")

                        img_filename = f"item_{item_counter}_{int(current_time)}.jpg"
                        img_save_path = os.path.join(CAPTURES_DIR, img_filename)
                        cv2.imwrite(img_save_path, roi if roi.size > 0 else frame)

                        log_inspection_record(
                            item_id=item_counter,
                            classification=final_classification,
                            confidence=conf,
                            solidity=solidity,
                            ar=aspect_ratio,
                            color_std=color_std,
                            img_path=img_save_path
                        )

                        actuate_sorting_arm(final_classification)

        # Counter display
        cv2.putText(display_frame, f"Inspected: {item_counter}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Conveyor Inspection Dashboard", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 [SYSTEM] Quitting...")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    if arduino:
        arduino.close()
        print("🔌 [HARDWARE] Serial connection closed cleanly.")