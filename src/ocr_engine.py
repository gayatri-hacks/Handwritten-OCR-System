"""
OCR Engine module for Handwritten OCR System.
Provides OCR capabilities using Tesseract and a custom CNN model.
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional, Union
import pytesseract
from dataclasses import dataclass
import json


@dataclass
class OCRResult:
    """Represents the result of OCR on an image."""
    text: str
    confidence: float
    bounding_boxes: List[Dict]
    words: List[Dict]
    
    def __str__(self):
        return f"Text: {self.text}\nConfidence: {self.confidence:.2f}%"


class OCREngine:
    """Main OCR engine for handwritten text recognition."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the OCR engine.
        
        Args:
            config: Configuration dictionary for OCR settings
        """
        self.config = config or self._default_config()
        self.tesseract_config = self._get_tesseract_config()
        
        # Try to load custom model (optional)
        self.model = None
        self.use_tesseract = True
        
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
        
        # Perform OCR using Tesseract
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
        """Apply preprocessing steps optimized for OCR."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Denoise
        if self.config.get('denoise', True):
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Enhance contrast
        if self.config.get('enhance_contrast', True):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        
        # Threshold
        threshold = self.config.get('threshold', 128)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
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
    
    # Initialize OCR engine
    engine = OCREngine()
    
    # Create test image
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

