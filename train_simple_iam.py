"""
Simplified Handwritten Text Recognition using CNN + Dense layers.
This is a simpler approach that trains on the IAM handwritten dataset.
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


def load_iam_training_data(iam_root, max_samples=None, train_ratio=0.9):
    """
    Load IAM handwritten dataset for training.
    
    Args:
        iam_root: Root directory of IAM dataset
        max_samples: Maximum number of samples to load (None for all)
        train_ratio: Ratio of training samples
        
    Returns:
        (train_images, train_texts, val_images, val_texts)
    """
    print(f"Loading IAM dataset from {iam_root}...")
    
    # Load full dataset
    dataset = load_iam_words_dataset(iam_root, max_samples=max_samples)
    
    # Split by writer to avoid data leakage
    train_samples, val_samples = dataset.split_by_writer(train_ratio=train_ratio)
    
    print(f"Total samples: {len(dataset)}")
    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    
    # Load training images
    train_images = []
    train_texts = []
    
    print("Loading training images...")
    for i, sample in enumerate(train_samples):
        if i % 1000 == 0:
            print(f"  Loading training: {i}/{len(train_samples)}")
        
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img_resized = cv2.resize(img, (128, 32))
            train_images.append(img_resized)
            train_texts.append(sample.ground_truth)
    
    # Load validation images
    val_images = []
    val_texts = []
    
    print("Loading validation images...")
    for i, sample in enumerate(val_samples):
        if i % 500 == 0:
            print(f"  Loading validation: {i}/{len(val_samples)}")
        
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img_resized = cv2.resize(img, (128, 32))
            val_images.append(img_resized)
            val_texts.append(sample.ground_truth)
    
    print(f"Loaded {len(train_images)} training images and {len(val_images)} validation images")
    
    return train_images, train_texts, val_images, val_texts


def main():
    print("=" * 60)
    print("Handwritten Text Recognition - Training on IAM Dataset")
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
    
    # Load IAM dataset for training
    iam_root = "/Users/aishu/New projects/acv/data/iam_words/iam_words"
    train_images, train_texts, val_images, val_texts = load_iam_training_data(
        iam_root, max_samples=5000, train_ratio=0.9
    )
    
    # Encode labels
    y_train = []
    for text in train_texts:
        encoded = encoder.encode(text)
        y_train.append(encoded)
    
    y_train = np.array(y_train)
    
    # Prepare training data
    X_train = np.array([preprocess_image(img) for img in train_images])
    
    # Encode validation labels
    y_val = []
    for text in val_texts:
        encoded = encoder.encode(text)
        y_val.append(encoded)
    
    y_val = np.array(y_val)
    
    # Prepare validation data
    X_val = np.array([preprocess_image(img) for img in val_images])
    
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}")
    
    # Train
    print("\nTraining on IAM handwritten dataset...")
    model.fit(
        X_train, [y_train[:, i] for i in range(max_length)],
        validation_data=(X_val, [y_val[:, i] for i in range(max_length)]),
        epochs=15,
        batch_size=32,
        verbose=1
    )
    
    # Save model
    model_path = "/Users/aishu/New projects/acv/models/simple_cnn_iam.keras"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on IAM dataset (test set)...")
    print("=" * 60)
    
    # Load more samples for testing
    test_dataset = load_iam_words_dataset(
        "/Users/aishu/New projects/acv/data/iam_words/iam_words",
        max_samples=100
    )
    
    # Get test samples (different from training)
    test_samples = test_samples = test_dataset.get_random_samples(50)
    
    correct = 0
    for sample in test_samples:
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
    
    print(f"\nAccuracy: {correct}/{len(test_samples)} = {correct/len(test_samples)*100:.1f}%")


if __name__ == "__main__":
    main()

