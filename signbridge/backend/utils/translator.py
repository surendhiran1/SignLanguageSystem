from transformers import MarianMTModel, MarianTokenizer
import logging
import torch
import os

class TranslationService:
    """
    Local NLP-based translation service using Hugging Face MarianMT models.
    Runs entirely on device without external API calls.
    """
    
    # Supported languages with their MarianMT codes
    # We focus on English as source since gestures are detected in English
    SUPPORTED_LANGUAGES = {
        'en': 'English',
        'es': 'Spanish',
        'fr': 'French',
        'de': 'German',
        'it': 'Italian',
        'pt': 'Portuguese',
        'ru': 'Russian',
        'zh': 'Chinese',
        'ja': 'Japanese',
        'ko': 'Korean',
        'hi': 'Hindi',
        'ar': 'Arabic',
        'ta': 'Tamil',
        'kn': 'Kannada'
    }
    
    def __init__(self, device=None):
        """
        Initialize translation service
        Args:
            device: 'cuda', 'cpu', or 'mps' (for Mac)
        """
        if device:
            self.device = device
        else:
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
                
        self.logger = logging.getLogger(__name__)
        self.models = {}  # Cache for loaded models
        self.tokenizers = {} # Cache for loaded tokenizers
        
        self.logger.info(f"Translation Service initialized on {self.device}")

    def _get_model_name(self, source_lang, target_lang):
        """Map language codes to local NLP model names"""
        # Mapping for specific language pairs that don't follow the standard pattern
        special_mappings = {
            'en-ta': 'Helsinki-NLP/opus-mt-en-dra', # English to Dravidian
            'en-kn': 'Helsinki-NLP/opus-mt-en-dra', # English to Dravidian
        }
        
        key = f"{source_lang}-{target_lang}"
        if key in special_mappings:
            return special_mappings[key]
            
        # Default pattern for MarianMT
        return f"Helsinki-NLP/opus-mt-{source_lang}-{target_lang}"

    def _load_model(self, source_lang, target_lang):
        """Load model and tokenizer for a specific language pair"""
        model_key = f"{source_lang}-{target_lang}"
        
        if model_key not in self.models:
            model_name = self._get_model_name(source_lang, target_lang)
            try:
                self.logger.info(f"Loading local NLP model: {model_name}")
                tokenizer = MarianTokenizer.from_pretrained(model_name)
                model = MarianMTModel.from_pretrained(model_name).to(self.device)
                
                self.models[model_key] = model
                self.tokenizers[model_key] = tokenizer
            except Exception as e:
                self.logger.error(f"Failed to load NLP model {model_name}: {str(e)}")
                return None, None
                
        return self.models[model_key], self.tokenizers[model_key]

    def translate(self, text, target_lang='es', source_lang='en'):
        """
        Translate text using local NLP model
        
        Args:
            text: Text to translate
            target_lang: Target language code
            source_lang: Source language code (defaults to English for SignBridge)
            
        Returns:
            Translated text
        """
        try:
            if not text or text.strip() == '':
                return ""
            
            if target_lang == source_lang:
                return text

            # Load model for this language pair
            model, tokenizer = self._load_model(source_lang, target_lang)
            
            if not model or not tokenizer:
                return f"[NLP Model not found for {source_lang}->{target_lang}]"

            # Add language prefix for multilingual models if needed
            processed_text = text
            if source_lang == 'en' and target_lang in ['ta', 'kn']:
                # MarianMT Dravidian models use prefixes like >>tam<< or >>kan<<
                lang_mapping = {'ta': '>>tam<<', 'kn': '>>kan<<'}
                prefix = lang_mapping.get(target_lang, '')
                processed_text = f"{prefix} {text}"

            # Prepare input
            batch = tokenizer([processed_text], return_tensors="pt").to(self.device)
            
            # Generate translation
            with torch.no_grad():
                generated_ids = model.generate(**batch)
            
            # Decode result
            translated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return translated_text
            
        except Exception as e:
            self.logger.error(f"Local translation error: {str(e)}")
            return f"[Translation failed locally: {str(e)}]"
    
    def detect_language(self, text):
        """
        Local language detection (Simplified)
        Real language detection would require another model like langdetect or fasttext
        For this project, we assume source is English as it comes from the model labels.
        """
        return 'en'
    
    def get_supported_languages(self):
        """Return dictionary of supported languages"""
        return self.SUPPORTED_LANGUAGES
