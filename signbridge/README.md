# 🤟 SignBridge - Sign Language to Multilingual Text & Speech

SignBridge is an AI-powered application that converts hand movements (sign language) into text, translates it into multiple languages, and provides read-aloud functionality. Built with MediaPipe, scikit-learn, and modern web technologies.

## ✨ Features

- **Real-time Sign Recognition**: Detects 21 hand landmarks using MediaPipe and classifies gestures 
- **Multi-language Translation**: Supports 12+ languages via Google Translate API 
- **Text-to-Speech**: Read-aloud functionality using Web Speech API 
- **User Dashboard**: Clean, responsive interface with camera feed and translation history
- **Sentence Building**: Combines individual gestures into coherent sentences 

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Node.js (optional, for frontend development)
- Webcam

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/signbridge.git
cd signbridge
```

2. **Set up Python environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r backend/requirements.txt
```

3. **Collect training data** (for 40 important signs)
```bash
cd backend
python data_collection/collect_gestures.py --gesture hello --samples 200
python data_collection/collect_gestures.py --gesture thank_you --samples 200
python data_collection/collect_gestures.py --gesture yes --samples 200
python data_collection/collect_gestures.py --gesture no --samples 200
python data_collection/collect_gestures.py --gesture help --samples 200
python data_collection/collect_gestures.py --gesture water --samples 200
# Add more gestures as needed
```

4. **Train the model**
```bash
python model/train_model.py
```

5. **Run the backend server**
```bash
python app.py
```

6. **Open the frontend**
- Open `frontend/index.html` in your browser
- Or serve with a simple HTTP server:
```bash
cd frontend
python -m http.server 8000
```
- Navigate to `http://localhost:8000`

### Using Docker

```bash
cd docker
docker-compose up --build
```

## 🧠 Model Training

The system uses a Random Forest classifier trained on 63 landmark coordinates (21 landmarks × 3 coordinates). To train on your own gestures:

1. Run data collection for each gesture
2. Train the model with `train_model.py`
3. Test with real-time detection

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/detect` | POST | Detect gesture from image |
| `/api/translate` | POST | Translate text |
| `/api/languages` | GET | Get supported languages |
| `/api/tts` | POST | Text-to-speech |
| `/api/history` | POST | Save translation history |

## 🗂️ Project Structure

```
signbridge/
├── backend/           # Flask backend
│   ├── app.py         # Main application
│   ├── data_collection/ # Gesture data collection
│   ├── model/         # Trained models
│   └── utils/         # Helper modules
├── frontend/          # HTML/CSS/JS frontend
│   ├── index.html     # Main dashboard
│   ├── style.css      # Styling
│   └── script.js      # Frontend logic
└── docker/            # Docker configuration
```

## 🎯 Important Signs Covered

The system is designed to recognize 40+ important signs including:
- **Greetings**: hello, goodbye, thank_you, please, sorry
- **Questions**: what, where, who, why, when, how
- **Basic needs**: help, food, water, bathroom, yes, no
- **Alphabet**: A-Z for fingerspelling
- **Common phrases**: I_love_you, how_are_you, my_name_is

## 🔧 Troubleshooting

### Camera not working
- Ensure camera permissions are granted in browser
- Try changing camera index in `collect_gestures.py`
- On Linux, ensure user is in `video` group

### Model accuracy low
- Collect more samples (300+ per gesture)
- Ensure good lighting conditions
- Vary hand positions during data collection

### Translation not working
- Check internet connection
- API key may be required for high volume
- Use LibreTranslate for offline translation

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- MediaPipe for hand tracking 
- scikit-learn for machine learning
- translatorai for translation services 
- Web Speech API for text-to-speech 
