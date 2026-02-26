"""
Simplified Handwritten Text Recognition using CNN + Dense layers.
This is a simpler approach that treats each output position as a classification task.
"""
import os
import numpy as np
import cv2
from typing import List, Tuple

# TensorFlow imports
import tensorflow as tf

keras = tf.keras
layers = tf.keras.layers

# Local imports
from src.iam_words_loader import load_iam_words_dataset


class CharacterEncoder:
    """Encode and decode characters."""
    
    def __init__(self):
        self.characters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-\''
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.characters)}
        self.char_to_idx['<BLANK>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.characters) + 1
        self.max_length = 15
    
    def encode(self, text: str) -> np.ndarray:
        """Encode text to indices."""
        encoded = [self.char_to_idx.get(c, 0) for c in text]
        # Truncate or pad
        if len(encoded) > self.max_length:
            encoded = encoded[:self.max_length]
        else:
            encoded = encoded + [0] * (self.max_length - len(encoded))
        return np.array(encoded)
    
    def decode(self, indices: np.ndarray) -> str:
        """Decode indices to text."""
        text = []
        prev_idx = None
        for idx in indices:
            if idx == 0 or idx == prev_idx:
                continue
            if idx in self.idx_to_char:
                text.append(self.idx_to_char[idx])
            prev_idx = idx
        return ''.join(text)


def build_model(input_height=32, input_width=128, num_classes=69, max_length=15):
    """Build a CNN-based model for character recognition."""
    
    # Input
    input_img = layers.Input(shape=(input_height, input_width, 1))
    x = input_img
    
    # CNN layers
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 32x64
    
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 16x32
    
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)  # 16x32
    
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layers
    x = layers.Dense(512)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Output - predict each character position
    # For each position, predict the character
    outputs = []
    for i in range(max_length):
        out = layers.Dense(num_classes, activation='softmax', name=f'char_{i}')(x)
        outputs.append(out)
    
    model = keras.Model(inputs=input_img, outputs=outputs)
    
    return model


def preprocess_image(image, target_width=128, target_height=32):
    """Preprocess image for the model."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Resize
    resized = cv2.resize(gray, (target_width, target_height))
    
    # Normalize
    normalized = resized.astype('float32') / 255.0
    
    # Add channel
    if len(normalized.shape) == 2:
        normalized = np.expand_dims(normalized, axis=-1)
    
    return normalized


def create_training_data(num_samples=3000):
    """Create synthetic training data."""
    from PIL import Image, ImageDraw, ImageFont
    
    print(f"Creating {num_samples} training samples...")
    
    images = []
    texts = []
    
    # Common words
    words = [
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
        "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
        "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
        "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
        "hello", "world", "machine", "learning", "deep", "neural", "network",
        "move", "stop", "from", "life", "more", "meeting", "made", "labour",
        "nominating", "gaitskell", "peers", "any", "attack", "leader", "party",
        "election", "government", "british", "parliament", "political", "debate",
        "A", "MOVE", "to", "stop", "Mr.", "from", "nominating", "any", "more",
        "Labour", "life", "Peers", "is", "to", "be", "made", "at", "a", "meeting"
    ]
    
    fonts = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttc",
    ]
    
    for i in range(num_samples):
        text = words[i % len(words)]
        
        # Image size
        w = min(len(text) * 12 + 20, 128)
        h = 32
        
        img = Image.new('L', (w, h), 255)
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.truetype(fonts[i % len(fonts)], 16)
        except:
            font = ImageFont.load_default()
        
        # Draw
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((w - tw) // 2, (h - th) // 2), text, fill=0, font=font)
        
        img_arr = np.array(img)
        img_arr = cv2.resize(img_arr, (128, 32))
        
        # Add noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 8, img_arr.shape).astype(np.uint8)
            img_arr = cv2.add(img_arr, noise)
        
        images.append(img_arr)
        texts.append(text)
    
    return images, texts


def main():
    print("=" * 60)
    print("Handwritten Text Recognition - Training")
    print("=" * 60)
    
    # Encoder
    encoder = CharacterEncoder()
    max_length = encoder.max_length
    
    # Build model
    model = build_model(
        input_height=32,
        input_width=128,
        num_classes=encoder.num_classes,
        max_length=max_length
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'] * max_length
    )
    
    model.summary()
    
    # Create data
    images, texts = create_training_data(2000)
    
    # Encode labels
    y_data = []
    for text in texts:
        encoded = encoder.encode(text)
        y_data.append(encoded)
    
    y_data = np.array(y_data)
    
    # Prepare X
    X_data = np.array([preprocess_image(img) for img in images])
    
    # Split
    split = int(0.9 * len(X_data))
    X_train, X_val = X_data[:split], X_data[split:]
    y_train, y_val = y_data[:split], y_data[split:]
    
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}")
    
    # Train
    print("\nTraining...")
    model.fit(
        X_train, [y_train[:, i] for i in range(max_length)],
        validation_data=(X_val, [y_val[:, i] for i in range(max_length)]),
        epochs=15,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate on IAM
    print("\n" + "=" * 60)
    print("Evaluating on IAM dataset...")
    print("=" * 60)
    
    dataset = load_iam_words_dataset(
        "/Users/aishu/New projects/acv/data/iam_words/iam_words",
        max_samples=30
    )
    
    correct = 0
    for i in range(len(dataset)):
        sample = dataset[i]
        
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        
        processed = preprocess_image(img)
        processed = np.expand_dims(processed, axis=0)
        
        preds = model.predict(processed, verbose=0)
        
        # Get predicted indices
        pred_indices = [np.argmax(p[0]) for p in preds]
        pred_text = encoder.decode(np.array(pred_indices))
        
        is_correct = pred_text.lower() == sample.ground_truth.lower()
        if is_correct:
            correct += 1
        
        status = '✓' if is_correct else '✗'
        print(f"True: {sample.ground_truth:20s} | Pred: {pred_text:20s} | {status}")
    
    print(f"\nAccuracy: {correct}/{len(dataset)} = {correct/len(dataset)*100:.1f}%")


if __name__ == "__main__":
    main()

