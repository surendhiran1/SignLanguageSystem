import cv2
import mediapipe as mp
import numpy as np

class HandDetector:
    """
    Hand tracking module using MediaPipe
    Detects 21 landmarks per hand with high accuracy 
    """
    def __init__(self, static_mode=False, max_hands=2, detection_con=0.5, track_con=0.5):
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None
        
    def find_hands(self, img, draw=True):
        """Detect hands in the image and draw landmarks"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        
        if self.results.multi_hand_landmarks and draw:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img, 
                    hand_lms, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0,255,0), thickness=2)
                )
        return img
    
    def get_landmarks(self, img, hand_no=0):
        """
        Extract 21 landmarks (x,y,z coordinates) for a specific hand
        Returns flattened array of 63 values (21 * 3) 
        """
        landmark_list = []
        if self.results and self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_no]
                for lm in hand.landmark:
                    h, w, c = img.shape
                    # Normalize coordinates
                    landmark_list.extend([lm.x, lm.y, lm.z])
        return landmark_list
    
    def get_hand_count(self):
        """Return number of hands detected"""
        if self.results and self.results.multi_hand_landmarks:
            return len(self.results.multi_hand_landmarks)
        return 0
