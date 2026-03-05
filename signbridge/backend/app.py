from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import pickle
import base64
import os
import pandas as pd
from pathlib import Path
import logging

from utils.hand_detector import HandDetector
from utils.translator import TranslationService
import threading

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access
logging.basicConfig(level=logging.INFO)

# Initialize components
detector = HandDetector()
translator = TranslationService()
detection_lock = threading.Lock()

# Load trained model
MODEL_PATH = Path(__file__).parent / 'model' / 'gesture_model.pkl'
LABEL_PATH = Path(__file__).parent / 'model' / 'keypoint_classifier_label.csv'

model = None
labels = []

def load_model():
    global model, labels
    try:
        if MODEL_PATH.exists():
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            # Load labels
            if LABEL_PATH.exists():
                labels_df = pd.read_csv(LABEL_PATH)
                labels = labels_df['label'].tolist()
                logging.info(f"Model loaded successfully with {len(labels)} classes")
            else:
                logging.warning("Label file not found.")
        else:
            logging.warning("Model not found. Please train the model first.")
    except Exception as e:
        logging.error(f"Error loading model: {str(e)}")

# Initial load
load_model()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'supported_languages': translator.get_supported_languages()
    })

@app.route('/api/detect', methods=['POST'])
def detect_gesture():
    """
    Detect gesture from webcam frame
    Expects base64 encoded image
    Returns predicted gesture label
    """
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'].split(',')[1])
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Detect hands with lock to prevent MediaPipe concurrency issues
        with detection_lock:
            img = detector.find_hands(img, draw=False)
            landmarks = detector.get_landmarks(img)
            hand_count = detector.get_hand_count()
        
        if len(landmarks) == 63:
            if model is not None:
                # Predict gesture
                landmarks_array = np.array(landmarks).reshape(1, -1)
                prediction = model.predict(landmarks_array)[0]
                confidence = np.max(model.predict_proba(landmarks_array))
                
                return jsonify({
                    'success': True,
                    'gesture': prediction,
                    'confidence': float(confidence),
                    'hands_detected': hand_count
                })
            else:
                return jsonify({
                    'success': False,
                    'gesture': 'MODEL_NOT_TRAINED',
                    'message': 'Model not trained yet',
                    'hands_detected': hand_count
                })
        else:
            return jsonify({
                'success': False,
                'gesture': None,
                'message': 'No hand detected or insufficient landmarks',
                'hands_detected': hand_count
            })
            
    except Exception as e:
        logging.error(f"Detection error: {str(e)}")
        # If it's a model issue, try reloading
        if 'predict' in str(e):
            load_model()
        return jsonify({'error': str(e)}), 500

@app.route('/api/translate', methods=['POST'])
def translate_text():
    """
    Translate text to target language
    """
    try:
        data = request.json
        text = data.get('text', '')
        target_lang = data.get('target_lang', 'es')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        translated = translator.translate(text, target_lang)
        
        return jsonify({
            'success': True,
            'original': text,
            'translated': translated,
            'target_language': target_lang
        })
        
    except Exception as e:
        logging.error(f"Translation error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/languages', methods=['GET'])
def get_languages():
    """Get supported languages"""
    return jsonify({
        'success': True,
        'languages': translator.get_supported_languages()
    })

@app.route('/api/tts', methods=['POST'])
def text_to_speech():
    """
    Generate speech audio from text
    """
    try:
        from gtts import gTTS
        import tempfile
        
        data = request.json
        text = data.get('text', '')
        lang = data.get('lang', 'en')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Generate speech
        tts = gTTS(text=text, lang=lang, slow=False)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name
        
        # Return audio file
        return send_file(tmp_path, mimetype='audio/mpeg', as_attachment=False)
        
    except Exception as e:
        logging.error(f"TTS error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['POST'])
def save_history():
    """Save translation to history"""
    try:
        data = request.json
        # In production, save to database
        # For now, just log it
        logging.info(f"Translation history: {data}")
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Try to load model again if it wasn't available at start
    if model is None:
        load_model()
    app.run(host='0.0.0.0', port=5001, debug=True)
