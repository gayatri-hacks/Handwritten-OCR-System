"""
Improved CRNN Training Script for Handwritten Text Recognition - Fixed Version.
Uses CNN + Bidirectional LSTM with CTC loss for better sequence modeling.
"""
import os
import numpy as np
import cv2
import sys
import random

# TensorFlow imports
import tensorflow as tf
keras = tf.keras
layers = tf.keras.layers

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.iam_words_loader import load_iam_words_dataset


class CharacterEncoder:
    """Encode and decode characters for CTC-based CRNN."""
    
    def __init__(self, characters=None):
        if characters is None:
            characters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-\''
        self.characters = characters
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(characters)}
        self.char_to_idx['<BLANK>'] = 0  # CTC blank token
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(characters) + 1  # +1 for blank
    
    def encode(self, text):
        """Encode text to numeric indices."""
        encoded = [self.char_to_idx.get(c, 0) for c in text]
        return np.array(encoded)
    
    def decode(self, indices):
        """Decode indices to text using CTC decoding (remove blanks and duplicates)."""
        text = []
        prev_idx = None
        for idx in indices:
            if idx == 0 or idx == prev_idx:  # Skip blank and duplicates
                continue
            if idx in self.idx_to_char:
                text.append(self.idx_to_char[idx])
            prev_idx = idx
        return ''.join(text)
    
    def get_max_length(self, texts):
        """Get maximum length of texts in dataset."""
        return max(len(t) for t in texts)


def build_crnn_model(input_height=32, input_width=128, num_classes=70):
    """
    Build a CRNN model with CNN feature extractor + Bidirectional LSTM.
    This version uses standard categorical crossentropy (simpler and more stable).
    
    Architecture:
    - CNN: Extract spatial features from input image
    - Reshape: Convert to sequence format for RNN
    - BiLSTM x2: Model sequential dependencies
    - Dense: Output with softmax for each timestep
    """
    input_img = layers.Input(shape=(input_height, input_width, 1), name='input_image')
    
    # CNN Feature Extractor
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(input_img)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 32->16
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 16->8
    
    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)  # 8->4, width unchanged
    
    # Block 4
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)  # 4->2
    
    # Reshape: (batch, height, width, channels) -> (batch, width, features)
    new_shape = (-1, x.shape[-1] * x.shape[-3])  # (batch, 2, 512)
    x = layers.Reshape(new_shape)(x)
    
    # Bidirectional LSTM layers for sequence modeling
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    
    # Output: predict character for each timestep (32 timesteps)
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = keras.Model(inputs=input_img, outputs=output, name='crnn_model')
    return model


def preprocess_image(img, width=128, height=32):
    """Preprocess image for model."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Apply adaptive thresholding for better contrast
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    gray = 255 - gray  # Invert back
    
    # Resize maintaining aspect ratio with padding
    h, w = gray.shape
    target_ratio = width / height
    img_ratio = w / h
    
    if img_ratio > target_ratio:
        new_w = width
        new_h = int(width / img_ratio)
    else:
        new_h = height
        new_w = int(height * img_ratio)
    
    resized = cv2.resize(gray, (new_w, new_h))
    
    # Pad to target size
    padded = np.zeros((height, width), dtype=np.uint8)
    y_offset = (height - new_h) // 2
    x_offset = (width - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    # Normalize
    normalized = padded.astype('float32') / 255.0
    if len(normalized.shape) == 2:
        normalized = np.expand_dims(normalized, axis=-1)
    
    return normalized


def augment_image(img):
    """Apply data augmentation to increase training variety."""
    img = img.copy()
    
    # Random rotation
    if random.random() > 0.5:
        angle = random.uniform(-5, 5)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    
    # Random noise
    if random.random() > 0.5:
        noise = np.random.normal(0, random.uniform(5, 15), img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img


def decode_sequence_predictions(pred, encoder):
    """Decode sequence predictions to text - maps each timestep to a character."""
    # pred shape: (timesteps, num_classes)
    # Take argmax at each timestep
    pred_indices = np.argmax(pred, axis=-1)
    
    # Convert to text (skip blanks and duplicates)
    text = []
    prev_idx = None
    for idx in pred_indices:
        if idx == 0 or idx == prev_idx:  # Skip blank (0) and duplicates
            continue
        if idx in encoder.idx_to_char:
            text.append(encoder.idx_to_char[idx])
        prev_idx = idx
    
    return ''.join(text)


def main():
    print("=" * 70)
    print("Improved CRNN Training - Fixed Version")
    print("=" * 70)
    
    # Settings
    MAX_SAMPLES = 3000
    EPOCHS = 20
    BATCH_SIZE = 32
    INPUT_WIDTH = 128
    INPUT_HEIGHT = 32
    NUM_TIMESTEPS = 32  # Output sequence length from CNN+LSTM
    
    # Load dataset
    print("\n1. Loading IAM dataset...")
    iam_root = "data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=MAX_SAMPLES)
    
    print(f"   Total samples: {len(dataset)}")
    
    # Create encoder
    encoder = CharacterEncoder()
    print(f"   Character classes: {encoder.num_classes}")
    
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
            # Apply augmentation
            img = augment_image(img)
            X_train.append(preprocess_image(img, INPUT_WIDTH, INPUT_HEIGHT))
            y_train.append(sample.ground_truth)
    
    X_val = []
    y_val = []
    
    for sample in val_samples:
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X_val.append(preprocess_image(img, INPUT_WIDTH, INPUT_HEIGHT))
            y_val.append(sample.ground_truth)
    
    print(f"   Loaded: {len(X_train)} train, {len(X_val)} val")
    
    # Convert to arrays
    X_train = np.array(X_train)
    X_val = np.array(X_val)
    
    # Prepare labels - map each character to all timesteps
    # This is a "many-to-many" approach where each output position gets the same label
    def prepare_sequence_labels(texts, encoder, num_timesteps):
        """Prepare labels for sequence-to-sequence training."""
        # Create label array: (num_samples, num_timesteps)
        labels = np.zeros((len(texts), num_timesteps), dtype=np.int32)
        
        for i, text in enumerate(texts):
            encoded = encoder.encode(text)
            text_len = len(encoded)
            
            # Distribute characters across timesteps
            if text_len > 0:
                # Map each character to multiple timesteps for longer texts
                for j, char_idx in enumerate(encoded):
                    # Position mapping
                    pos = int(j * num_timesteps / max(text_len, 1))
                    pos = min(pos, num_timesteps - 1)
                    labels[i, pos] = char_idx
        
        return labels
    
    y_train_seq = prepare_sequence_labels(y_train, encoder, NUM_TIMESTEPS)
    y_val_seq = prepare_sequence_labels(y_val, encoder, NUM_TIMESTEPS)
    
    print(f"\n   Label shape: {y_train_seq.shape}")
    
    # Build model
    print("\n3. Building CRNN model...")
    model = build_crnn_model(
        input_height=INPUT_HEIGHT,
        input_width=INPUT_WIDTH,
        num_classes=encoder.num_classes
    )
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/crnn_seq_best.keras',
            save_best_only=True,
            monitor='val_loss',
            mode='min'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    ]
    
    # Train
    print("\n4. Training...")
    history = model.fit(
        X_train, y_train_seq,
        validation_data=(X_val, y_val_seq),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save model
    print("\n5. Saving model...")
    os.makedirs("models", exist_ok=True)
    model.save("models/crnn_seq_trained.keras")
    print("Model saved to models/crnn_seq_trained.keras")
    
    # Quick test
    print("\n6. Quick test:")
    correct = 0
    for i in range(min(10, len(X_val))):
        pred = model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_sequence_predictions(pred, encoder)
        true_text = y_val[i]
        
        is_correct = pred_text.lower() == true_text.lower()
        if is_correct:
            correct += 1
        status = '✓' if is_correct else '✗'
        print(f"   {status} True: '{true_text}' | Pred: '{pred_text}'")
    
    print(f"\n   Quick Accuracy: {correct}/10 = {correct*10}%")
    
    # Comprehensive evaluation
    print("\n7. Comprehensive evaluation:")
    total_correct = 0
    char_correct = 0
    total_chars = 0
    
    for i in range(len(X_val)):
        pred = model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_sequence_predictions(pred, encoder)
        true_text = y_val[i]
        
        if pred_text.lower() == true_text.lower():
            total_correct += 1
        
        # Character-level accuracy
        min_len = min(len(pred_text), len(true_text))
        for j in range(min_len):
            if pred_text[j].lower() == true_text[j].lower():
                char_correct += 1
        total_chars += max(len(pred_text), len(true_text))
    
    word_acc = total_correct / len(X_val) * 100
    char_acc = char_correct / total_chars * 100 if total_chars > 0 else 0
    print(f"   Word Accuracy: {total_correct}/{len(X_val)} = {word_acc:.2f}%")
    print(f"   Char Accuracy: {char_correct}/{total_chars} = {char_acc:.2f}%")


if __name__ == "__main__":
    main()

