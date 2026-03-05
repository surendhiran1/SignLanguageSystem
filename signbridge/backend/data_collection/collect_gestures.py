import cv2
import csv
import os
import argparse
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.hand_detector import HandDetector

class GestureDataCollector:
    """
    Collect hand landmark data for training gesture recognition models
    Based on MediaPipe landmark extraction approach 
    """
    
    def __init__(self, dataset_path='dataset/gesture_data.csv'):
        self.detector = HandDetector()
        self.dataset_path = Path(__file__).parent / dataset_path
        
        # Create directory if it doesn't exist
        self.dataset_path.parent.mkdir(exist_ok=True)
        
        # Initialize CSV file with headers if it doesn't exist
        if not self.dataset_path.exists():
            with open(self.dataset_path, 'w', newline='') as f:
                writer = csv.writer(f)
                # 21 landmarks × 3 coordinates = 63 features + label
                header = [f'{coord}{i}' for i in range(21) for coord in ['x', 'y', 'z']]
                header.append('label')
                writer.writerow(header)
    
    def collect_data(self, gesture_name, num_samples=200):
        """
        Collect landmark data for a specific gesture
        
        Args:
            gesture_name: Name of the gesture (e.g., 'hello', 'thank_you')
            num_samples: Number of frames to capture
        """
        cap = cv2.VideoCapture(0)
        cap.set(3, 1280)  # Width
        cap.set(4, 720)   # Height
        
        collected = 0
        collecting = False
        
        print(f"\n=== Collecting data for gesture: {gesture_name} ===")
        print("Press 'SPACE' to start/stop collecting")
        print("Press 'q' to quit")
        print(f"Target: {num_samples} samples\n")
        
        while True:
            success, img = cap.read()
            if not success:
                break
                
            img = cv2.flip(img, 1)  # Mirror image
            img = self.detector.find_hands(img)
            
            # Display status
            status_color = (0, 255, 0) if collecting else (0, 0, 255)
            status_text = f"COLLECTING: {collected}/{num_samples}" if collecting else f"READY - Press SPACE to start collecting {gesture_name}"
            cv2.putText(img, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, status_color, 2)
            cv2.putText(img, f"Gesture: {gesture_name}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Get landmarks and save if collecting
            landmarks = self.detector.get_landmarks(img)
            hand_count = self.detector.get_hand_count()
            
            if collecting and hand_count > 0 and len(landmarks) == 63:
                # Save landmarks to CSV
                with open(self.dataset_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    row = landmarks + [gesture_name]
                    writer.writerow(row)
                
                collected += 1
                
                # Visual feedback
                cv2.putText(img, "SAVED!", (img.shape[1] - 150, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if collected >= num_samples:
                    print(f"✓ Completed collecting {num_samples} samples for {gesture_name}")
                    collecting = False
                    break
            
            cv2.imshow("Gesture Data Collection", img)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space bar
                collecting = not collecting
                status = "started" if collecting else "stopped"
                print(f"Collection {status}")
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"✓ Saved {collected} samples to {self.dataset_path}")
        return collected

def main():
    parser = argparse.ArgumentParser(description='Collect gesture data for training')
    parser.add_argument('--gesture', type=str, required=True, 
                       help='Name of the gesture to collect')
    parser.add_argument('--samples', type=int, default=200,
                       help='Number of samples to collect')
    args = parser.parse_args()
    
    collector = GestureDataCollector()
    collector.collect_data(args.gesture, args.samples)

if __name__ == "__main__":
    main()
