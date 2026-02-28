"""
OCR Engine module for Handwritten OCR System.
Provides OCR capabilities using Tesseract and a custom CNN/CRNN model trained on IAM dataset.
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional, Union
import pytesseract
from dataclasses import dataclass
import json

# TensorFlow imports
try:
    import tensorflow as tf
    keras = tf.keras
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False


@dataclass
class OCRResult:
    """Represents the result of OCR on an image."""
    text: str
    confidence: float
    bounding_boxes: List[Dict]
    words: List[Dict]
    
    def __str__(self):
        return f"Text: {self.text}\nConfidence: {self.confidence:.2f}%"


class CharacterEncoder:
    """Encode and decode characters for the CRNN model."""
    
    def __init__(self):
        # Character set (English letters, digits, and common symbols)
        self.characters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-\''
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.characters)}
        self.char_to_idx['<BLANK>'] = 0  # CTC blank token
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.characters) + 1  # +1 for blank
    
    def encode(self, text: str) -> np.ndarray:
        """Encode text to numeric indices."""
        encoded = [self.char_to_idx.get(c, 0) for c in text]
        return np.array(encoded)
    
    def decode(self, indices: np.ndarray) -> str:
        """Decode indices to text (remove blanks and duplicates)."""
        text = []
        prev_idx = None
        for idx in indices:
            if idx == 0 or idx == prev_idx:  # Skip blank and duplicates
                continue
            if idx in self.idx_to_char:
                text.append(self.idx_to_char[idx])
            prev_idx = idx
        return ''.join(text)


class IAMOCRModel:
    """
    IAM-trained OCR model for handwritten text recognition.
    This model is trained on the IAM handwritten dataset.
    """
    
    def __init__(self, model_path: Optional[str] = None, input_height: int = 32, input_width: int = 200):
        """
        Initialize the IAM OCR model.
        
        Args:
            model_path: Path to trained Keras model (optional)
            input_height: Height of input images
            input_width: Width of input images
        """
        self.input_height = input_height
        self.input_width = input_width
        self.encoder = CharacterEncoder()
        self.model = None
        self.model_path = model_path
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            # Try to find default model (check trained models first)
            default_paths = [
                'models/crnn_handwritten_trained.keras',
                'models/crnn_handwritten_best.keras', 
                'models/crnn_iam_trained.keras',
                'models/crnn_iam_trained.h5',
                '/Users/aishu/New projects/acv/models/crnn_handwritten_trained.keras'
            ]
            for path in default_paths:
                if os.path.exists(path):
                    print(f"Found model at: {path}")
                    self.load_model(path)
                    break
    
    def load_model(self, model_path: str) -> None:
        """Load a trained Keras model."""
        if not HAS_TENSORFLOW:
            print("Error: TensorFlow not available")
            return
        
        print(f"Loading IAM model from {model_path}")
        self.model = keras.models.load_model(model_path)
        self.model_path = model_path
        print("Model loaded successfully!")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for the model."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Resize to model input size
        resized = cv2.resize(gray, (self.input_width, self.input_height))
        
        # Normalize to [0, 1]
        normalized = resized.astype('float32') / 255.0
        
        # Add channel and batch dimensions
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
        normalized = np.expand_dims(normalized, axis=0)
        
        return normalized
    
    def predict(self, image: np.ndarray) -> str:
        """
        Predict text from a handwritten image.
        
        Args:
            image: Input image (grayscale or BGR)
            
        Returns:
            Recognized text
        """
        if self.model is None:
            # Return message if no model loaded
            return "[No model loaded - please train model first]"
        
        # Preprocess
        processed = self.preprocess_image(image)
        
        # Predict
        predictions = self.model.predict(processed, verbose=0)[0]
        
        # Decode predictions to text
        predicted_indices = np.argmax(predictions, axis=-1)
        text = self.encoder.decode(predicted_indices)
        
        return text
    
    def predict_batch(self, images: List[np.ndarray]) -> List[str]:
        """Predict text from multiple images."""
        results = []
        for img in images:
            text = self.predict(img)
            results.append(text)
        return results


class OCREngine:
    """Main OCR engine for handwritten text recognition."""
    
    def __init__(self, config: Optional[Dict] = None, use_iam_model: bool = True):
        """
        Initialize the OCR engine.
        
        Args:
            config: Configuration dictionary for OCR settings
            use_iam_model: Whether to use IAM-trained model (True) or Tesseract (False)
        """
        self.config = config or self._default_config()
        self.tesseract_config = self._get_tesseract_config()
        
        # Initialize IAM model for handwritten text recognition
        self.iam_model = None
        self.use_iam_model = use_iam_model
        self.use_tesseract = not use_iam_model
        
        if use_iam_model:
            # Try to load IAM-trained model
            self.iam_model = IAMOCRModel()
            if self.iam_model.model is not None:
                print("Using IAM-trained model for handwritten text recognition")
            else:
                print("Warning: IAM model not loaded, falling back to Tesseract")
                self.use_tesseract = True
                self.use_iam_model = False
        
    def _default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'psm': 6,  # Page segmentation mode (6 = assume a single block of text)
            'oem': 3,  # OCR Engine mode (3 = default, using LSTM only)
            'lang': 'eng',
            'whitelist': 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ',
            'threshold': 128,
            'denoise': True,
            'enhance_contrast': True
        }
    
    def _get_tesseract_config(self) -> str:
        """Get Tesseract configuration string."""
        config = []
        config.append(f"--psm {self.config.get('psm', 6)}")
        config.append(f"--oem {self.config.get('oem', 3)}")
        
        if 'whitelist' in self.config:
            config.append(f"-c tessedit_char_whitelist={self.config['whitelist']}")
        
        return ' '.join(config)
    
    def recognize(self, image: np.ndarray, preprocess: bool = True) -> OCRResult:
        """
        Perform OCR on an image.
        
        Args:
            image: Input image (grayscale or BGR)
            preprocess: Whether to apply preprocessing
            
        Returns:
            OCRResult object with recognized text and metadata
        """
        # Preprocess if needed
        if preprocess:
            processed = self._preprocess_for_ocr(image)
        else:
            processed = image
        
        # Ensure grayscale
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Use IAM-trained model if available
        if self.use_iam_model and self.iam_model is not None and self.iam_model.model is not None:
            try:
                # Use the IAM-trained model for prediction
                text = self.iam_model.predict(processed)
                
                return OCRResult(
                    text=text,
                    confidence=80.0,  # Estimated confidence
                    bounding_boxes=[],
                    words=[{'text': text, 'x': 0, 'y': 0, 'width': 0, 'height': 0, 'confidence': 80.0}]
                )
            except Exception as e:
                print(f"IAM model prediction error: {e}")
                # Fall back to Tesseract
        
        # Use Tesseract as fallback
        try:
            custom_config = r'--oem 3 --psm 6'
            data = pytesseract.image_to_data(
                processed, 
                config=custom_config,
                output_type=pytesseract.Output.DICT
            )
            
            # Extract text
            text = pytesseract.image_to_string(processed, config=custom_config)
            
            # Calculate average confidence
            confidences = [int(conf) for conf in data['conf'] if conf != '-1']
            avg_confidence = np.mean(confidences) if confidences else 0
            
            # Extract bounding boxes
            bounding_boxes = self._extract_bounding_boxes(data)
            words = self._extract_words(data)
            
            return OCRResult(
                text=text.strip(),
                confidence=avg_confidence,
                bounding_boxes=bounding_boxes,
                words=words
            )
            
        except Exception as e:
            print(f"Tesseract OCR error: {e}")
            # Return empty result on error
            return OCRResult(
                text="",
                confidence=0,
                bounding_boxes=[],
                words=[]
            )
    
    def recognize_from_file(self, image_path: str, preprocess: bool = True) -> OCRResult:
        """
        Perform OCR on an image file.
        
        Args:
            image_path: Path to the image file
            preprocess: Whether to apply preprocessing
            
        Returns:
            OCRResult object
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        return self.recognize(image, preprocess)
    
    def _preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing steps optimized for handwritten OCR."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Denoise - important for handwritten text
        if self.config.get('denoise', True):
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Enhance contrast using CLAHE - critical for handwriting
        if self.config.get('enhance_contrast', True):
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        
        # Adaptive thresholding - better for variable handwriting
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def _extract_bounding_boxes(self, data: Dict) -> List[Dict]:
        """Extract bounding box information from Tesseract output."""
        boxes = []
        n_boxes = len(data['text'])
        
        for i in range(n_boxes):
            text = data['text'][i].strip()
            if text:  # Only include non-empty text
                box = {
                    'text': text,
                    'x': data['left'][i],
                    'y': data['top'][i],
                    'width': data['width'][i],
                    'height': data['height'][i],
                    'confidence': data['conf'][i]
                }
                boxes.append(box)
        
        return boxes
    
    def _extract_words(self, data: Dict) -> List[Dict]:
        """Extract word-level information from Tesseract output."""
        words = []
        n_boxes = len(data['text'])
        
        for i in range(n_boxes):
            text = data['text'][i].strip()
            if text:
                word = {
                    'text': text,
                    'x': data['left'][i],
                    'y': data['top'][i],
                    'width': data['width'][i],
                    'height': data['height'][i],
                    'confidence': data['conf'][i]
                }
                words.append(word)
        
        return words
    
    def recognize_batch(self, images: List[np.ndarray], 
                       preprocess: bool = True) -> List[OCRResult]:
        """
        Perform OCR on multiple images.
        
        Args:
            images: List of input images
            preprocess: Whether to apply preprocessing
            
        Returns:
            List of OCRResult objects
        """
        results = []
        for img in images:
            result = self.recognize(img, preprocess)
            results.append(result)
        return results
    
    def set_model_path(self, model_path: str) -> None:
        """
        Set a custom model path for IAM-based OCR.
        
        Args:
            model_path: Path to trained Keras model
        """
        if self.iam_model is None:
            self.iam_model = IAMOCRModel(model_path)
        else:
            self.iam_model.load_model(model_path)
        
        if self.iam_model.model is not None:
            self.use_iam_model = True
            self.use_tesseract = False
            print(f"Model loaded from {model_path}")


class CNNCharRecognizer:
    """CNN-based character recognition model (placeholder for custom model)."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the CNN character recognizer.
        
        Args:
            model_path: Path to trained model (optional)
        """
        self.model = None
        self.model_path = model_path
        self.input_shape = (32, 32, 1)  # Default input shape
        self.num_classes = 62  # A-Z, a-z, 0-9
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """Load a trained model from file."""
        print(f"Loading model from {model_path}")
        # In a real implementation, this would load a trained Keras/PyTorch model
        # self.model = load_model(model_path)
    
    def preprocess_char(self, char_image: np.ndarray) -> np.ndarray:
        """
        Preprocess a character image for the model.
        
        Args:
            char_image: Input character image
            
        Returns:
            Preprocessed image ready for model input
        """
        # Resize to model input size
        resized = cv2.resize(char_image, (self.input_shape[0], self.input_shape[1]))
        
        # Normalize to [0, 1]
        normalized = resized.astype('float32') / 255.0
        
        # Add channel dimension
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
        
        return normalized
    
    def predict(self, char_image: np.ndarray) -> Tuple[str, float]:
        """
        Predict the character in an image.
        
        Args:
            char_image: Input character image
            
        Returns:
            Tuple of (predicted_char, confidence)
        """
        if self.model is None:
            # Return dummy prediction if no model loaded
            return '?', 0.0
        
        # Preprocess
        processed = self.preprocess_char(char_image)
        processed = np.expand_dims(processed, axis=0)
        
        # Predict
        predictions = self.model.predict(processed)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        # Map to character
        char = self._class_to_char(predicted_class)
        
        return char, float(confidence)
    
    def _class_to_char(self, class_idx: int) -> str:
        """Convert class index to character."""
        if class_idx < 10:
            return str(class_idx)
        elif class_idx < 36:
            return chr(ord('A') + class_idx - 10)
        else:
            return chr(ord('a') + class_idx - 36)


def test_ocr_engine():
    """Test the OCR engine with sample images."""
    print("Testing OCR Engine")
    print("-" * 30)
    
    # Initialize OCR engine with IAM model
    engine = OCREngine(use_iam_model=True)
    
    # Create test image with handwritten-like text
    test_img = np.ones((100, 300), dtype=np.uint8) * 255
    cv2.putText(test_img, "Hello World", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    
    # Recognize
    result = engine.recognize(test_img, preprocess=False)
    
    print(f"Recognized: {result.text}")
    print(f"Confidence: {result.confidence:.2f}%")
    print(f"Words found: {len(result.words)}")
    
    return engine, result


if __name__ == "__main__":
    test_ocr_engine()

