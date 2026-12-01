import os
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DATASET_DIR = os.path.join(BASE_DIR, "real_dataset")

# 1. Load fine-tuned weights from train-4
model_path = os.path.join(BASE_DIR, 'runs', 'detect', 'train-4', 'weights', 'best.pt')
print(f"Loading model: {model_path}")
model = YOLO(model_path)

# 2. Collect all image files from real_dataset
valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
image_files = []
for root, _, files in os.walk(REAL_DATASET_DIR):
    for file in files:
        if file.lower().endswith(valid_exts):
            image_files.append(os.path.join(root, file))

def trigger_servo(class_name, confidence):
    print("--------------------------------------------------")
    print(f"[IR SENSOR TRIGGERED] Object Detected!")
    print(f"[AI ANALYSIS] Category: {class_name.upper()} | Confidence: {confidence:.1f}%")
    
    if class_name == "shape_defect":
        print("[HARDWARE ACTION] Rotating Servo to BIN 1 (Shape Defect Bin)")
    elif class_name == "color_defect":
        print("[HARDWARE ACTION] Rotating Servo to BIN 2 (Color Defect Bin)")
    elif class_name == "correct":
        print("[HARDWARE ACTION] Rotating Servo to BIN 3 (Approved/Correct Bin)")
    print("--------------------------------------------------\n")

# 3. Process ALL images
print(f"[SUCCESS] Found {len(image_files)} total images. Starting full inspection (Press 'q' on preview window to quit anytime)...\n")

stopped = False
for i, img_path in enumerate(image_files, 1):
    if stopped:
        break
    print(f"[{i}/{len(image_files)}] Processing: {os.path.basename(img_path)}")
    img = cv2.imread(img_path)
    if img is None:
        continue
        
    results = model(img)
    
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0]) * 100
            trigger_servo(class_name, confidence)
            
        annotated_frame = r.plot()
        cv2.imshow("Conveyor Belt Stream Inspection", annotated_frame)
        
        # 500ms delay per frame; press 'q' to break early
        if cv2.waitKey(500) & 0xFF == ord('q'):
            print("\n[USER ACTION] Inspection stopped manually.")
            stopped = True
            break

cv2.destroyAllWindows()
print("[COMPLETE] Full Inspection Finished!")