"""
CRNN (Convolutional Recurrent Neural Network) for Handwritten Text Recognition.
This implements a deep learning model for recognizing handwritten text.
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# Check for deep learning frameworks
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import tensorflow as tf

    keras = tf.keras
    layers = tf.keras.layers
    HAS_TENSORFLOW = True

except ImportError:
    HAS_TENSORFLOW = False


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


class CRNNModel:
    """CRNN model for handwritten text recognition."""
    
    def __init__(self, input_height: int = 32, input_width: int = 128, num_classes: int = 63):
        """
        Initialize CRNN model.
        
        Args:
            input_height: Height of input images
            input_width: Width of input images
            num_classes: Number of character classes
        """
        self.input_height = input_height
        self.input_width = input_width
        self.num_classes = num_classes
        self.model = None
        self.framework = None
        self.encoder = CharacterEncoder()
        
        # Prefer TensorFlow for this implementation
        if HAS_TENSORFLOW:
            self._build_tensorflow_model()
        elif HAS_TORCH:
            self._build_pytorch_model()
        else:
            print("Warning: No deep learning framework available")
    
    def _build_pytorch_model(self):
        """Build PyTorch CRNN model."""
        if not HAS_TORCH:
            return
        
        class CRNN(nn.Module):
            def __init__(self, num_classes):
                super(CRNN, self).__init__()
                
                # CNN (Feature extraction)
                self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
                self.bn1 = nn.BatchNorm2d(32)
                self.pool1 = nn.MaxPool2d(2, 2)  # 32 -> 16
                
                self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
                self.bn2 = nn.BatchNorm2d(64)
                self.pool2 = nn.MaxPool2d(2, 2)  # 16 -> 8
                
                self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
                self.bn3 = nn.BatchNorm2d(128)
                self.pool3 = nn.MaxPool2d((2, 1))  # 8 -> 4, width unchanged
                
                self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
                self.bn4 = nn.BatchNorm2d(256)
                self.pool4 = nn.MaxPool2d((2, 1))  # 4 -> 2
                
                # RNN (Sequence modeling)
                self.lstm1 = nn.LSTM(256, 256, bidirectional=True, batch_first=True)
                self.lstm2 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
                
                # CTC (Output)
                self.fc = nn.Linear(512, num_classes)
            
            def forward(self, x):
                # CNN
                x = torch.relu(self.bn1(self.conv1(x)))
                x = self.pool1(x)
                
                x = torch.relu(self.bn2(self.conv2(x)))
                x = self.pool2(x)
                
                x = torch.relu(self.bn3(self.conv3(x)))
                x = self.pool3(x)
                
                x = torch.relu(self.bn4(self.conv4(x)))
                x = self.pool4(x)
                
                # Reshape for RNN: (batch, channels, height, width) -> (batch, width, channels*height)
                batch, channels, height, width = x.size()
                x = x.permute(0, 3, 1, 2)  # (batch, width, channels, height)
                x = x.reshape(batch, width, channels * height)
                
                # RNN
                x, _ = self.lstm1(x)
                x, _ = self.lstm2(x)
                
                # Output
                x = self.fc(x)
                return x
        
        self.model = CRNN(self.num_classes)
        self.framework = 'pytorch'
        print("PyTorch CRNN model created")
    
    def _build_tensorflow_model(self):
        """Build TensorFlow/Keras CRNN model."""
        if not HAS_TENSORFLOW:
            return
        
        # Input
        input_img = layers.Input(shape=(self.input_height, self.input_width, 1))
        x = input_img
        
        # CNN (Feature extraction)
        x = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)  # 32 -> 16
        
        x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)  # 16 -> 8
        
        x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 1))(x)  # 8 -> 4, width unchanged
        
        x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 1))(x)  # 4 -> 2
        
        # Reshape for RNN: (batch, height, width, channels) -> (batch, width, features)
        new_shape = (-1, x.shape[-1] * x.shape[-3])  # (batch, 2, 512)
        x = layers.Reshape(new_shape)(x)
        
        # RNN (Bidirectional LSTM)
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
        
        # Output
        x = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = keras.Model(inputs=input_img, outputs=x)
        self.framework = 'tensorflow'
        print("TensorFlow CRNN model created")
    
    def summary(self):
        """Print model summary."""
        if self.model:
            self.model.summary()
    
    def preprocess_image(self, image: np.ndarray, target_size: Tuple[int, int] = None) -> np.ndarray:
        """
        Preprocess image for the model.
        
        Args:
            image: Input image (grayscale or BGR)
            target_size: Target size (height, width)
            
        Returns:
            Preprocessed image normalized to [0, 1]
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Resize
        target_size = target_size or (self.input_height, self.input_width)
        resized = cv2.resize(gray, (target_size[1], target_size[0]))
        
        # Normalize to [0, 1]
        normalized = resized.astype('float32') / 255.0
        
        # Add channel dimension
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
        
        return normalized
    
    def predict(self, image: np.ndarray) -> str:
        """
        Predict text from image.
        
        Args:
            image: Input image
            
        Returns:
            Predicted text
        """
        if self.model is None:
            return ""
        
        # Preprocess
        processed = self.preprocess_image(image)
        processed = np.expand_dims(processed, axis=0)  # Add batch dimension
        
        # Predict
        if self.framework == 'tensorflow':
            predictions = self.model.predict(processed, verbose=0)
        else:
            with torch.no_grad():
                processed_tensor = torch.FloatTensor(processed).permute(0, 3, 1, 2)
                predictions = self.model(processed_tensor).numpy()
        
        # Decode predictions
        predicted_indices = np.argmax(predictions[0], axis=-1)
        text = self.encoder.decode(predicted_indices)
        
        return text
    
    def predict_batch(self, images: List[np.ndarray]) -> List[str]:
        """Predict text from multiple images."""
        results = []
        for img in images:
            text = self.predict(img)
            results.append(text)
        return results


def create_synthetic_training_data(num_samples: int = 1000) -> Tuple[List[np.ndarray], List[str]]:
    """
    Create synthetic training data for the CRNN model.
    
    This generates synthetic handwritten-like images using various fonts and transformations.
    """
    import os
    from PIL import Image, ImageDraw, ImageFont
    
    print(f"Creating {num_samples} synthetic training samples...")
    
    images = []
    texts = []
    
    # Sample texts (common English words)
    sample_texts = [
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
        "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
        "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
        "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
        "hello", "world", "machine", "learning", "deep", "neural", "network",
        "computer", "vision", "artificial", "intelligence", "data", "science"
    ]
    
    # Available fonts (use system fonts)
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttc",
        "/Library/Fonts/Times New Roman.ttf",
    ]
    
    for i in range(num_samples):
        text = sample_texts[i % len(sample_texts)]
        
        # Create image
        width, height = 200, 50
        img = Image.new('L', (width, height), color=255)
        draw = ImageDraw.Draw(img)
        
        # Try to use a font
        font_size = 24
        try:
            font = ImageFont.truetype(font_paths[i % len(font_paths)], font_size)
        except:
            font = ImageFont.load_default()
        
        # Draw text (centered)
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (width - text_width) // 2
        y = (height - text_height) // 2
        draw.text((x, y), text, fill=0, font=font)
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Add noise (simulate handwritten)
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 10, img_array.shape).astype(np.uint8)
            img_array = cv2.add(img_array, noise)
        
        # Random rotation
        if np.random.random() > 0.5:
            angle = np.random.uniform(-5, 5)
            h, w = img_array.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            img_array = cv2.warpAffine(img_array, M, (w, h), borderValue=255)
        
        images.append(img_array)
        texts.append(text)
    
    print(f"Created {len(images)} training samples")
    return images, texts


def train_crnn_model(num_epochs: int = 10, batch_size: int = 16):
    """
    Train the CRNN model on synthetic data.
    
    Note: For real handwritten recognition, you'd want to train on the IAM dataset.
    """
    print("=" * 60)
    print("Training CRNN Model for Handwritten Recognition")
    print("=" * 60)
    
    # Create model
    model = CRNNModel(input_height=32, input_width=200)
    
    # Create synthetic training data
    images, texts = create_synthetic_training_data(1000)
    
    # Encode labels
    encoded_labels = [model.encoder.encode(text) for text in texts]
    
    # Split into train/val
    split_idx = int(0.8 * len(images))
    train_images = images[:split_idx]
    train_labels = encoded_labels[:split_idx]
    val_images = images[split_idx:]
    val_labels = encoded_labels[split_idx:]
    
    print(f"Training samples: {len(train_images)}")
    print(f"Validation samples: {len(val_images)}")
    
    if model.framework == 'tensorflow':
        # Train TensorFlow model
        model.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Prepare data
        train_data = np.array([
            model.preprocess_image(img, (32, 200)) for img in train_images
        ])
        val_data = np.array([
            model.preprocess_image(img, (32, 200)) for img in val_images
        ])
        
        # Train
        model.model.fit(
            train_data, np.array(train_labels),
            validation_data=(val_data, np.array(val_labels)),
            epochs=num_epochs,
            batch_size=batch_size
        )
        
        # Evaluate
        print("\nEvaluation on validation set:")
        correct = 0
        for i, img in enumerate(val_images[:20]):
            pred = model.predict(img)
            true = val_labels[i]
            true_text = model.encoder.decode(true)
            if pred.lower() == true_text.lower():
                correct += 1
            print(f"True: {true_text:20s} | Pred: {pred:20s}")
        
        print(f"\nAccuracy: {correct}/20 = {correct/20*100:.1f}%")
    
    return model


def test_crnn_on_iam(model: CRNNModel, num_samples: int = 20):
    """Test the CRNN model on IAM handwritten dataset."""
    print("\n" + "=" * 60)
    print(f"Testing CRNN on IAM Handwritten Dataset ({num_samples} samples)")
    print("=" * 60)
    
    # Load IAM dataset
    from src.iam_words_loader import load_iam_words_dataset
    
    iam_root = "/Users/aishu/New projects/acv/data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=num_samples)
    
    correct = 0
    results = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        
        # Load image
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        
        # Resize to model input
        img_resized = cv2.resize(img, (200, 32))
        
        # Predict
        predicted = model.predict(img_resized)
        
        # Compare
        is_correct = predicted.lower() == sample.ground_truth.lower()
        if is_correct:
            correct += 1
        
        results.append({
            'true': sample.ground_truth,
            'predicted': predicted,
            'correct': is_correct
        })
        
        print(f"True: {sample.ground_truth:20s} | Pred: {predicted:20s} | {'✓' if is_correct else '✗'}")
    
    accuracy = correct / len(results) * 100
    print(f"\n{'='*60}")
    print(f"Accuracy: {correct}/{len(results)} = {accuracy:.1f}%")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    print("CRNN Handwritten Text Recognition")
    print("=" * 60)
    print(f"PyTorch available: {HAS_TORCH}")
    print(f"TensorFlow available: {HAS_TENSORFLOW}")
    
    # Create and test model
    model = CRNNModel()
    model.summary()
    
    # Test on synthetic image
    print("\nTesting on synthetic image...")
    test_img = np.random.randint(0, 256, (50, 200), dtype=np.uint8)
    result = model.predict(test_img)
    print(f"Random image prediction: '{result}'")
    
    # Test on IAM dataset
    test_crnn_on_iam(model, num_samples=20)

