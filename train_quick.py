"""
Quick Training Script for Simple CNN on IAM Handwritten Dataset.
Uses a simpler architecture that directly predicts each character position.
"""
import os
import numpy as np
import cv2
import sys

# TensorFlow imports
import tensorflow as tf
keras = tf.keras
layers = tf.keras.layers

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    
    def encode(self, text):
        encoded = [self.char_to_idx.get(c, 0) for c in text]
        if len(encoded) > self.max_length:
            encoded = encoded[:self.max_length]
        else:
            encoded = encoded + [0] * (self.max_length - len(encoded))
        return np.array(encoded)
    
    def decode(self, indices):
        text = []
        prev_idx = None
        for idx in indices:
            if idx == 0 or idx == prev_idx:
                continue
            if idx in self.idx_to_char:
                text.append(self.idx_to_char[idx])
            prev_idx = idx
        return ''.join(text)


def build_simple_cnn(num_classes, max_length, input_height=32, input_width=128):
    """Build a simpler CNN model that predicts each character position."""
    input_img = layers.Input(shape=(input_height, input_width, 1))
    x = input_img
    
    # CNN layers
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 16x64
    
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 8x32
    
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)  # 8x32
    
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
    outputs = []
    for i in range(max_length):
        out = layers.Dense(num_classes, activation='softmax', name=f'char_{i}')(x)
        outputs.append(out)
    
    model = keras.Model(inputs=input_img, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'] * max_length
    )
    return model


def preprocess_image(img, width=128, height=32):
    """Preprocess image for model."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    resized = cv2.resize(gray, (width, height))
    normalized = resized.astype('float32') / 255.0
    if len(normalized.shape) == 2:
        normalized = np.expand_dims(normalized, axis=-1)
    return normalized


def main():
    print("=" * 60)
    print("Quick CNN Training on IAM Dataset")
    print("=" * 60)
    
    # Settings
    MAX_SAMPLES = 2000  # More samples for better accuracy
    EPOCHS = 10
    BATCH_SIZE = 32
    
    # Load dataset
    print("\n1. Loading IAM dataset...")
    iam_root = "data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=MAX_SAMPLES)
    
    print(f"   Total samples: {len(dataset)}")
    
    # Split by writer
    train_samples, val_samples = dataset.split_by_writer(train_ratio=0.9)
    print(f"   Train: {len(train_samples)}, Val: {len(val_samples)}")
    
    # Load images
    print("\n2. Loading images...")
    X_train = []
    y_train = []
    
    for i, sample in enumerate(train_samples):
        if i % 500 == 0:
            print(f"   Loading train: {i}/{len(train_samples)}")
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X_train.append(preprocess_image(img))
            y_train.append(sample.ground_truth)
    
    X_val = []
    y_val = []
    
    for i, sample in enumerate(val_samples):
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X_val.append(preprocess_image(img))
            y_val.append(sample.ground_truth)
    
    print(f"   Loaded: {len(X_train)} train, {len(X_val)} val")
    
    # Encode labels
    encoder = CharacterEncoder()
    max_length = encoder.max_length
    
    y_train_enc = [encoder.encode(t) for t in y_train]
    y_val_enc = [encoder.encode(t) for t in y_val]
    
    # Transpose for multi-output
    y_train_transposed = []
    y_val_transposed = []
    for i in range(max_length):
        y_train_transposed.append(np.array([y[i] for y in y_train_enc]))
        y_val_transposed.append(np.array([y[i] for y in y_val_enc]))
    
    X_train = np.array(X_train)
    X_val = np.array(X_val)
    
    # Build model
    print("\n3. Building model...")
    model = build_simple_cnn(encoder.num_classes, max_length)
    model.summary()
    
    # Train
    print("\n4. Training...")
    model.fit(
        X_train, y_train_transposed,
        validation_data=(X_val, y_val_transposed),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    
    # Save model
    print("\n5. Saving model...")
    os.makedirs("models", exist_ok=True)
    model.save("models/crnn_iam_trained.keras")
    print("Model saved to models/crnn_iam_trained.keras")
    
    # Quick test
    print("\n6. Quick test:")
    correct = 0
    for i in range(min(10, len(X_val))):
        preds = model.predict(X_val[i:i+1], verbose=0)
        pred_indices = [np.argmax(p[0]) for p in preds]
        pred_text = encoder.decode(np.array(pred_indices))
        true_text = y_val[i]
        is_correct = pred_text.lower() == true_text.lower()
        if is_correct:
            correct += 1
        status = '✓' if is_correct else '✗'
        print(f"   {status} True: '{true_text}' | Pred: '{pred_text}'")
    
    print(f"\n   Quick Accuracy: {correct}/10 = {correct*10}%")


if __name__ == "__main__":
    main()

