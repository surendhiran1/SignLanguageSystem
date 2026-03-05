import cv2
import mediapipe as mp
import csv
import os
import sys
from pathlib import Path

# Add signbridge backend to path to use HandDetector
signbridge_path = Path(__file__).parent / 'signbridge' / 'backend'
sys.path.append(str(signbridge_path))

from utils.hand_detector import HandDetector

def extract_from_dataset(data_dir, output_csv):
    detector = HandDetector(static_mode=True)
    
    # Create directory if it doesn't exist
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(exist_ok=True, parents=True)
    
    # Initialize CSV file with headers
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        # 21 landmarks × 3 coordinates = 63 features + label
        header = [f'{coord}{i}' for i in range(21) for coord in ['x', 'y', 'z']]
        header.append('label')
        writer.writerow(header)

    labels = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    label_map = {'0': 'A', '1': 'B', '2': 'L'}
    
    total_processed = 0
    total_saved = 0
    
    for label in labels:
        label_name = label_map.get(label, label)
        label_dir = os.path.join(data_dir, label)
        images = [f for f in os.listdir(label_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"Processing label: {label} -> {label_name} ({len(images)} images)")
        
        for img_name in images:
            img_path = os.path.join(label_dir, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
                
            total_processed += 1
            
            # Detect hands (static mode)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            detector.results = detector.hands.process(img_rgb)
            
            landmarks = detector.get_landmarks(img)
            
            if len(landmarks) == 63:
                with open(output_csv, 'a', newline='') as f:
                    writer = csv.writer(f)
                    row = landmarks + [label_name]
                    writer.writerow(row)
                total_saved += 1
            
            if total_processed % 50 == 0:
                print(f"Processed: {total_processed}, Saved: {total_saved}")

    print(f"\nFinal Result: Processed {total_processed} images, saved {total_saved} samples to {output_csv}")

if __name__ == "__main__":
    DATA_DIR = '/Users/surendhirans/Downloads/sign-language-detector-python-master/data'
    OUTPUT_CSV = '/Users/surendhirans/Downloads/sign-language-detector-python-master/signbridge/backend/data_collection/dataset/gesture_data.csv'
    extract_from_dataset(DATA_DIR, OUTPUT_CSV)
