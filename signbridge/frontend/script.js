// Configuration
const API_BASE_URL = 'http://localhost:5001/api';
let detectionInterval = null;
let isCameraActive = false;
let currentGesture = '';
let translationHistory = [];

// DOM Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const startBtn = document.getElementById('startCamera');
const stopBtn = document.getElementById('stopCamera');
const statusText = document.getElementById('statusText');
const handCountSpan = document.getElementById('handCount');
const confidenceSpan = document.getElementById('confidenceScore');
const currentGestureSpan = document.getElementById('currentGesture');
const originalTextDiv = document.getElementById('originalText');
const translatedTextDiv = document.getElementById('translatedText');
const translateBtn = document.getElementById('translateBtn');
const targetLanguageSelect = document.getElementById('targetLanguage');
const playAudioBtn = document.getElementById('playAudioBtn');
const speedControl = document.getElementById('speedControl');
const speedValue = document.getElementById('speedValue');
const historyList = document.getElementById('historyList');
const audioPlayer = document.getElementById('audioPlayer');

// Sentence builder for combining gestures
let sentenceBuffer = [];
let lastGestureTime = Date.now();
const SENTENCE_TIMEOUT = 2000; // 2 seconds

// Initialize
async function init() {
    // Check API health
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        if (data.status === 'healthy') {
            updateStatus('connected', 'Connected to server');
        } else {
            updateStatus('disconnected', 'Server error');
        }
    } catch (error) {
        updateStatus('disconnected', 'Cannot connect to server');
        console.error('Connection error:', error);
    }

    // Load supported languages
    loadLanguages();

    // Event listeners
    startBtn.addEventListener('click', startCamera);
    stopBtn.addEventListener('click', stopCamera);
    translateBtn.addEventListener('click', translateText);
    playAudioBtn.addEventListener('click', playAudio);
    speedControl.addEventListener('input', updateSpeedDisplay);
}

function updateStatus(state, message) {
    statusText.textContent = message;
    const dot = document.querySelector('.dot');
    if (state === 'connected') {
        dot.style.background = '#4caf50';
    } else {
        dot.style.background = '#f44336';
    }
}

async function loadLanguages() {
    try {
        const response = await fetch(`${API_BASE_URL}/languages`);
        const data = await response.json();
        if (data.success) {
            // Languages are hardcoded in HTML, but we could update dynamically
            console.log('Languages loaded:', data.languages);
        }
    } catch (error) {
        console.error('Failed to load languages:', error);
    }
}

async function startCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 1280, height: 720 }
        });
        video.srcObject = stream;

        // Wait for video to be ready
        video.onloadedmetadata = () => {
            isCameraActive = true;
            startBtn.disabled = true;
            stopBtn.disabled = false;

            // Start detection loop
            scheduleNextDetection();
            updateStatus('connected', 'Neural Vision Active');
        };
    } catch (error) {
        console.error('Camera error:', error);
        alert('Could not access camera. Please ensure camera permissions are granted.');
    }
}

function stopCamera() {
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(track => track.stop());
        video.srcObject = null;
    }

    isCameraActive = false;
    if (detectionInterval) {
        clearTimeout(detectionInterval);
        detectionInterval = null;
    }

    startBtn.disabled = false;
    stopBtn.disabled = true;

    updateStatus('connected', 'Vision feed terminated');
    handCountSpan.textContent = '0 Hands Detected';
    confidenceSpan.textContent = 'Confidence: --';
}

function scheduleNextDetection() {
    if (!isCameraActive) return;
    detectionInterval = setTimeout(async () => {
        await detectGesture();
        scheduleNextDetection();
    }, 400); // ~2.5 FPS
}

async function detectGesture() {
    if (!isCameraActive || video.videoWidth === 0) return;

    // Capture frame from video
    const context = canvas.getContext('2d', { willReadFrequently: true });
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Convert to base64
    const imageData = canvas.toDataURL('image/jpeg', 0.8);

    try {
        const response = await fetch(`${API_BASE_URL}/detect`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: imageData })
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const data = await response.json();

        if (data.success && data.gesture) {
            currentGesture = data.gesture;
            currentGestureSpan.textContent = currentGesture;
            confidenceSpan.textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

            // Build sentence from gestures 
            const now = Date.now();
            if (now - lastGestureTime > SENTENCE_TIMEOUT) {
                // New sentence
                sentenceBuffer = [currentGesture];
            } else {
                // Add to current sentence
                if (sentenceBuffer[sentenceBuffer.length - 1] !== currentGesture) {
                    sentenceBuffer.push(currentGesture);
                }
            }
            lastGestureTime = now;

            // Update original text
            originalTextDiv.textContent = sentenceBuffer.join(' ');
            translateBtn.disabled = false;
        } else {
            // No gesture detected in this frame
            // We keep the last recognized gesture on screen but can dim it
        }

        if (data.hands_detected !== undefined) {
            handCountSpan.textContent = `${data.hands_detected} Hand${data.hands_detected !== 1 ? 's' : ''} Detected`;
        }

    } catch (error) {
        console.error('Detection loop error:', error);
    }
}

async function translateText() {
    if (!originalTextDiv.textContent || originalTextDiv.textContent === '---') {
        alert('No text to translate');
        return;
    }

    const targetLang = targetLanguageSelect.value;

    try {
        const response = await fetch(`${API_BASE_URL}/translate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: originalTextDiv.textContent,
                target_lang: targetLang
            })
        });

        const data = await response.json();

        if (data.success) {
            translatedTextDiv.textContent = data.translated;

            // Enable play button
            playAudioBtn.disabled = false;

            // Add to history
            addToHistory(originalTextDiv.textContent, data.translated, targetLang);

            // Save to server
            try {
                await fetch(`${API_BASE_URL}/history`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        original: originalTextDiv.textContent,
                        translated: data.translated,
                        target_lang: targetLang,
                        timestamp: new Date().toISOString()
                    })
                });
            } catch (e) {
                console.warn('Could not save history to server', e);
            }
        }
    } catch (error) {
        console.error('Translation error:', error);
        alert('Translation failed. Please try again.');
    }
}

async function playAudio() {
    if (!translatedTextDiv.textContent || translatedTextDiv.textContent === '---') {
        alert('No translated text to read');
        return;
    }

    const text = translatedTextDiv.textContent;
    const lang = targetLanguageSelect.value;

    try {
        // Method 1: Web Speech API (browser native) 
        if ('speechSynthesis' in window) {
            // Cancel any ongoing speech
            window.speechSynthesis.cancel();

            const utterance = new SpeechSynthesisUtterance(text);
            utterance.lang = lang;
            utterance.rate = parseFloat(speedControl.value);

            // Try to find a voice for the language
            const voices = window.speechSynthesis.getVoices();
            const voice = voices.find(v => v.lang.startsWith(lang));
            if (voice) utterance.voice = voice;

            utterance.onstart = () => {
                playAudioBtn.innerHTML = '⏸ Pause';
            };

            utterance.onend = () => {
                playAudioBtn.innerHTML = '🔊 Play';
            };

            utterance.onerror = (e) => {
                console.error('Speech synthesis error', e);
                playAudioBtn.innerHTML = '🔊 Play';
            };

            window.speechSynthesis.speak(utterance);
        }
        // Method 2: Server-side TTS fallback
        else {
            const response = await fetch(`${API_BASE_URL}/tts`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, lang })
            });

            const blob = await response.blob();
            const url = URL.createObjectURL(blob);
            audioPlayer.src = url;
            audioPlayer.playbackRate = parseFloat(speedControl.value);
            audioPlayer.play();

            playAudioBtn.innerHTML = '⏸ Pause';
            audioPlayer.onended = () => {
                playAudioBtn.innerHTML = '🔊 Play';
            };
        }
    } catch (error) {
        console.error('TTS error:', error);
        alert(`Read aloud: "${text}"`);
    }
}

function updateSpeedDisplay() {
    speedValue.textContent = `${parseFloat(speedControl.value).toFixed(1)}x`;
}

function addToHistory(original, translated, lang) {
    const historyItem = {
        original,
        translated,
        lang,
        timestamp: new Date().toLocaleTimeString()
    };

    translationHistory.unshift(historyItem);
    if (translationHistory.length > 10) translationHistory.pop();

    renderHistory();
}

function renderHistory() {
    if (translationHistory.length === 0) {
        historyList.innerHTML = '<div class="history-empty">No translations yet</div>';
        return;
    }

    historyList.innerHTML = translationHistory.map(item => `
        <div class="history-item">
            <div>
                <div class="text">${item.original} → ${item.translated}</div>
                <div class="time">${item.timestamp}</div>
            </div>
            <span class="lang-badge">${item.lang}</span>
        </div>
    `).join('');
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', init);
// Ensure voices are loaded for Web Speech API
window.speechSynthesis.onvoiceschanged = () => {
    console.log('Voices updated');
};
