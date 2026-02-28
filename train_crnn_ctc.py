"""
Improved CRNN Training Script for Handwritten Text Recognition.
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


def build_crnn_model(input_height=32, input_width=128, num_classes=63):
    """
    Build a CRNN model with CNN feature extractor + Bidirectional LSTM + CTC.
    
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
    
    # Block 5 - Additional CNN for better feature extraction
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # Reshape: (batch, height, width, channels) -> (batch, width, height*channels)
    # This converts the 2D features to a sequence for the RNN
    new_shape = (-1, x.shape[-1] * x.shape[-3])  # (batch, 2, 512)
    x = layers.Reshape(new_shape)(x)
    
    # Bidirectional LSTM layers for sequence modeling
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    
    # Output layer - predict character for each timestep
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = keras.Model(inputs=input_img, outputs=output, name='crnn_model')
    return model


class CTCLayer(keras.layers.Layer):
    """Custom CTC Loss layer for training."""
    
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = keras.backend.ctc_batch_cost
    
    def call(self, y_true, y_pred):
        # Get input length for CTC
        input_length = tf.ones(shape=(tf.shape(y_pred)[0], 1)) * tf.cast(tf.shape(y_pred)[1], tf.float32)
        
        # Get label length
        label_length = tf.math.reduce_sum(
            tf.cast(y_true != -1, tf.float32), axis=1, keepdims=True
        )
        
        # Calculate CTC loss
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        
        return y_pred


def build_crnn_with_ctc(input_height=32, input_width=128, num_classes=63, max_label_length=20):
    """
    Build CRNN model with CTC loss for training.
    
    Args:
        input_height: Input image height
        input_width: Input image width
        num_classes: Number of character classes (including blank)
        max_label_length: Maximum length of labels
        
    Returns:
        Training model and prediction model
    """
    # Input layers
    input_img = layers.Input(shape=(input_height, input_width, 1), name='input_image')
    labels = layers.Input(shape=(max_label_length,), name='input_label')  # Labels for CTC
    
    # Build CNN + LSTM
    x = input_img
    
    # CNN blocks (same as above)
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)
    
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)
    
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # Reshape for RNN
    new_shape = (-1, x.shape[-1] * x.shape[-3])
    x = layers.Reshape(new_shape)(x)
    
    # Bidirectional LSTMs
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.25))(x)
    
    # Output
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    # CTC Loss
    ctc_layer = CTCLayer(name='ctc_loss')(labels, output)
    
    # Training model
    training_model = keras.Model(inputs=[input_img, labels], outputs=ctc_layer, name='crnn_training')
    
    # Prediction model (for inference)
    prediction_model = keras.Model(inputs=input_img, outputs=output, name='crnn_prediction')
    
    return training_model, prediction_model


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
    
    # Random dilation/erosion
    if random.random() > 0.5:
        kernel_size = random.randint(1, 2)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        if random.random() > 0.5:
            img = cv2.dilate(img, kernel, iterations=1)
        else:
            img = cv2.erode(img, kernel, iterations=1)
    
    return img


def decode_predictions(pred, encoder):
    """Decode CTC predictions to text."""
    # Greedy decoding - take argmax at each timestep
    pred_indices = np.argmax(pred, axis=-1)
    
    # Convert to text
    text = []
    prev_idx = None
    for idx in pred_indices:
        if idx == 0 or idx == prev_idx:  # Skip blank and duplicates
            continue
        if idx in encoder.idx_to_char:
            text.append(encoder.idx_to_char[idx])
        prev_idx = idx
    
    return ''.join(text)


def main():
    print("=" * 70)
    print("Improved CRNN Training with CTC Loss")
    print("=" * 70)
    
    # Settings
    MAX_SAMPLES = 3000  # More samples for better accuracy
    EPOCHS = 30
    BATCH_SIZE = 32
    INPUT_WIDTH = 128
    INPUT_HEIGHT = 32
    MAX_LABEL_LENGTH = 20  # Maximum label length
    
    # Load dataset
    print("\n1. Loading IAM dataset...")
    iam_root = "data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=MAX_SAMPLES)
    
    print(f"   Total samples: {len(dataset)}")
    
    # Analyze dataset
    texts = [sample.ground_truth for sample in dataset.samples]
    max_text_len = max(len(t) for t in texts)
    print(f"   Max text length: {max_text_len}")
    
    # Update max label length
    MAX_LABEL_LENGTH = min(max_text_len + 5, 25)  # Add some margin
    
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
            # Apply augmentation during training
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
    
    # Prepare labels for CTC
    def prepare_ctc_labels(texts, encoder, max_length):
        """Prepare labels for CTC training."""
        labels = np.zeros((len(texts), max_length), dtype=np.int32)
        lengths = []
        
        for i, text in enumerate(texts):
            encoded = encoder.encode(text)
            length = min(len(encoded), max_length)
            labels[i, :length] = encoded[:length]
            lengths.append(length)
        
        return labels, np.array(lengths)
    
    y_train_labels, train_lengths = prepare_ctc_labels(y_train, encoder, MAX_LABEL_LENGTH)
    y_val_labels, val_lengths = prepare_ctc_labels(y_val, encoder, MAX_LABEL_LENGTH)
    
    # Build model
    print("\n3. Building CRNN model with CTC...")
    training_model, prediction_model = build_crnn_with_ctc(
        input_height=INPUT_HEIGHT,
        input_width=INPUT_WIDTH,
        num_classes=encoder.num_classes,
        max_label_length=MAX_LABEL_LENGTH
    )
    
    # Compile with Adam optimizer
    training_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001)
    )
    
    training_model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/crnn_ctc_best.keras',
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
    
    # Custom training loop for CTC
    print("\n4. Training...")
    
    # Create dataset using tf.data for efficiency
    train_dataset = tf.data.Dataset.from_tensor_slices((
        (X_train, y_train_labels),
        y_train_labels
    ))
    train_dataset = train_dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((
        (X_val, y_val_labels),
        y_val_labels
    ))
    val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    # Train
    history = training_model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print("\n5. Saving model...")
    os.makedirs("models", exist_ok=True)
    prediction_model.save("models/crnn_ctc_trained.keras")
    print("Model saved to models/crnn_ctc_trained.keras")
    
    # Also save the encoder for inference
    import pickle
    with open('models/encoder.pkl', 'wb') as f:
        pickle.dump(encoder, f)
    print("Encoder saved to models/encoder.pkl")
    
    # Quick test
    print("\n6. Quick test:")
    correct = 0
    for i in range(min(10, len(X_val))):
        pred = prediction_model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_predictions(pred, encoder)
        true_text = y_val[i]
        
        is_correct = pred_text.lower() == true_text.lower()
        if is_correct:
            correct += 1
        status = '✓' if is_correct else '✗'
        print(f"   {status} True: '{true_text}' | Pred: '{pred_text}'")
    
    print(f"\n   Quick Accuracy: {correct}/10 = {correct*10}%")
    
    # More comprehensive evaluation
    print("\n7. Comprehensive evaluation on validation set:")
    total_correct = 0
    char_correct = 0
    total_chars = 0
    
    for i in range(len(X_val)):
        pred = prediction_model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_predictions(pred, encoder)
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
    char_acc = char_correct / total_chars * 100
    print(f"   Word Accuracy: {total_correct}/{len(X_val)} = {word_acc:.2f}%")
    print(f"   Char Accuracy: {char_correct}/{total_chars} = {char_acc:.2f}%")


if __name__ == "__main__":
    main()

