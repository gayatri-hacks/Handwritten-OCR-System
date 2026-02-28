"""
Improved CRNN Training Script for Handwritten Text Recognition.
Simplified architecture with better regularization for smaller datasets.
"""
import os
import numpy as np
import cv2
import sys
import random
from pathlib import Path

# TensorFlow imports
import tensorflow as tf
keras = tf.keras
layers = tf.keras.layers

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.iam_words_loader import load_iam_words_dataset


class CharacterEncoder:
    """Encode and decode characters for CTC-based CRNN."""
    
    def __init__(self, characters=None):
        if characters is None:
            # Simplified character set - removed special chars that cause issues
            characters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,\'-'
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


def build_crnn_model(input_height=32, input_width=128, num_classes=62):
    """
    Build a simpler CRNN model with better regularization.
    
    Architecture:
    - CNN: 3 blocks of Conv2D + BatchNorm + ReLU + MaxPool
    - Reshape: Convert to sequence format for RNN
    - BiLSTM: Single BiLSTM layer with dropout
    - Dense: Output
    """
    input_img = layers.Input(shape=(input_height, input_width, 1), name='input_image')
    x = input_img
    
    # CNN Feature Extractor - Block 1 (32 filters)
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 32->16
    
    # Block 2 (64 filters)
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 16->8
    
    # Block 3 (128 filters)
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)  # 8->4, width unchanged
    
    # Reshape: (batch, height, width, channels) -> (batch, width, height*channels)
    new_shape = (-1, x.shape[-1] * x.shape[-3])  # (batch, 4, 128)
    x = layers.Reshape(new_shape)(x)
    
    # Bidirectional LSTM - single layer with more units
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
    
    # Output layer
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = keras.Model(inputs=input_img, outputs=output, name='crnn_model')
    return model


class CTCLayer(keras.layers.Layer):
    """Custom CTC Loss layer for training."""
    
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = keras.backend.ctc_batch_cost
    
    def call(self, y_true, y_pred, label_length):
        # Get input length for CTC (number of timesteps)
        input_length = tf.ones(shape=(tf.shape(y_pred)[0], 1)) * tf.cast(tf.shape(y_pred)[1], tf.float32)
        
        # Use provided label lengths
        label_length = tf.cast(label_length, tf.float32)
        
        # Calculate CTC loss
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        
        return y_pred


def build_crnn_with_ctc(input_height=32, input_width=128, num_classes=62, max_label_length=32):
    """Build CRNN model with CTC loss for training."""
    # Input layers
    input_img = layers.Input(shape=(input_height, input_width, 1), name='input_image')
    labels = layers.Input(shape=(max_label_length,), name='input_label')
    label_length = layers.Input(shape=(1,), name='label_length', dtype=tf.int32)
    
    # Build CNN - 3 blocks only
    x = input_img
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 1))(x)
    
    # Reshape for RNN
    new_shape = (-1, x.shape[-1] * x.shape[-3])
    x = layers.Reshape(new_shape)(x)
    
    # Single BiLSTM with dropout
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
    
    # Output
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    # CTC Loss - pass label_length
    ctc_layer = CTCLayer(name='ctc_loss')(labels, output, label_length)
    
    # Training model
    training_model = keras.Model(inputs=[input_img, labels, label_length], outputs=ctc_layer, name='crnn_training')
    
    # Prediction model (for inference)
    prediction_model = keras.Model(inputs=input_img, outputs=output, name='crnn_prediction')
    
    return training_model, prediction_model


def preprocess_image(img, width=128, height=32):
    """Preprocess image for model - simpler preprocessing."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Simple normalization - just resize and normalize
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
    
    # Use INTER_AREA for downscaling
    if new_w < w:
        resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Pad to target size
    padded = np.zeros((height, width), dtype=np.uint8)
    y_offset = (height - new_h) // 2
    x_offset = (width - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    # Normalize to [0, 1]
    normalized = padded.astype('float32') / 255.0
    if len(normalized.shape) == 2:
        normalized = np.expand_dims(normalized, axis=-1)
    
    return normalized


def augment_image(img):
    """Apply light data augmentation."""
    img = img.copy()
    
    # Random rotation (small angle)
    if random.random() > 0.5:
        angle = random.uniform(-5, 5)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h), borderValue=255, borderMode=cv2.BORDER_REPLICATE)
    
    # Random noise (very light)
    if random.random() > 0.7:
        noise_std = random.uniform(3, 10)
        noise = np.random.normal(0, noise_std, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Random brightness adjustment (light)
    if random.random() > 0.7:
        brightness = random.uniform(0.9, 1.1)
        img = np.clip(img * brightness, 0, 255).astype(np.uint8)
    
    return img


def decode_predictions(pred, encoder):
    """Decode CTC predictions to text using greedy decoding."""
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


def decode_predictions_beam(pred, encoder, beam_width=10):
    """Decode CTC predictions using beam search."""
    # Simple beam search
    sequences = [([], 0.0)]  # (sequence, log_prob)
    
    for t in range(pred.shape[0]):
        new_sequences = []
        for seq, score in sequences:
            for c in range(pred.shape[1]):
                log_prob = pred[t, c]
                new_seq = seq.copy()
                
                # Add character if not blank and not same as previous
                if c != 0:
                    if len(new_seq) == 0 or new_seq[-1] != c:
                        new_seq.append(c)
                
                new_sequences.append((new_seq, score - log_prob))  # Use negative log prob
        
        # Keep top beam_width sequences
        new_sequences.sort(key=lambda x: x[1])
        sequences = new_sequences[:beam_width]
    
    # Return best sequence
    best_seq = sequences[0][0]
    text = []
    prev_idx = None
    for idx in best_seq:
        if idx == 0 or idx == prev_idx:
            continue
        if idx in encoder.idx_to_char:
            text.append(encoder.idx_to_char[idx])
        prev_idx = idx
    
    return ''.join(text)


def calculate_cer(predicted, ground_truth):
    """Calculate Character Error Rate."""
    if not ground_truth:
        return 1.0 if predicted else 0.0
    
    m, n = len(predicted), len(ground_truth)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if predicted[i-1] == ground_truth[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    
    return dp[m][n] / n


def main():
    print("=" * 70)
    print("Improved CRNN Training for Handwritten Text Recognition")
    print("=" * 70)
    
    # Settings - adjusted for smaller dataset
    MAX_SAMPLES = 5000  # Use more samples
    EPOCHS = 40
    BATCH_SIZE = 32
    INPUT_WIDTH = 128  # Reduced width for faster training
    INPUT_HEIGHT = 32
    MAX_LABEL_LENGTH = 20  # Reduced max length
    
    # Load dataset
    print("\n1. Loading IAM dataset...")
    iam_root = "data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=MAX_SAMPLES)
    
    print(f"   Total samples: {len(dataset)}")
    
    # Analyze dataset
    texts = [sample.ground_truth for sample in dataset.samples]
    max_text_len = max(len(t) for t in texts)
    avg_text_len = sum(len(t) for t in texts) / len(texts)
    print(f"   Max text length: {max_text_len}, Avg: {avg_text_len:.1f}")
    
    # Update max label length
    MAX_LABEL_LENGTH = min(int(avg_text_len * 1.5) + 2, 20)
    
    # Create encoder
    encoder = CharacterEncoder()
    print(f"   Character classes: {encoder.num_classes}")
    print(f"   Characters: {encoder.characters}")
    
    # Split by writer
    train_samples, val_samples = dataset.split_by_writer(train_ratio=0.85)
    print(f"   Train: {len(train_samples)}, Val: {len(val_samples)}")
    
    # Load and preprocess images
    print("\n2. Loading and preprocessing images...")
    X_train = []
    y_train = []
    
    for i, sample in enumerate(train_samples):
        if i % 1000 == 0:
            print(f"   Loading train: {i}/{len(train_samples)}")
        img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Apply light augmentation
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
    
    print(f"   Loaded: {len(X_train)} train, {len(X_val)} val images")
    
    # Convert to arrays
    X_train = np.array(X_train)
    X_val = np.array(X_val)
    
    # Prepare labels for CTC
    # CTC requires labels to be contiguous (no -1 in the middle)
    def prepare_ctc_labels(texts, encoder, max_length):
        """Prepare labels for CTC training - labels must be contiguous."""
        labels = []
        lengths = []
        
        for text in texts:
            encoded = encoder.encode(text)
            # Truncate if too long
            if len(encoded) > max_length:
                encoded = encoded[:max_length]
            labels.append(encoded)
            lengths.append(len(encoded))
        
        # Pad labels to same length with zeros (blank) at the end
        max_actual_len = max(lengths)
        padded_labels = np.zeros((len(texts), max_actual_len), dtype=np.int32)
        
        for i, (label, length) in enumerate(zip(labels, lengths)):
            padded_labels[i, :length] = label
        
        return padded_labels, np.array(lengths)
    
    # Get max length from actual data
    max_actual_length = max(len(encoder.encode(t)) for t in y_train)
    max_actual_length = min(max_actual_length, 16)  # Cap at 16
    
    y_train_labels, train_lengths = prepare_ctc_labels(y_train, encoder, max_actual_length)
    y_val_labels, val_lengths = prepare_ctc_labels(y_val, encoder, max_actual_length)
    
    print(f"   Max actual label length: {max_actual_length}")
    print(f"   Label shape: {y_train_labels.shape}")
    
    # Build model
    print("\n3. Building CRNN model with CTC...")
    training_model, prediction_model = build_crnn_with_ctc(
        input_height=INPUT_HEIGHT,
        input_width=INPUT_WIDTH,
        num_classes=encoder.num_classes,
        max_label_length=max_actual_length
    )
    
    # Compile with Adam optimizer with weight decay
    training_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001, weight_decay=1e-5)
    )
    
    training_model.summary()
    
    # Callbacks
    os.makedirs("models", exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/crnn_best_v2.keras',
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            save_weights_only=False
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.CSVLogger('training_log_v2.csv', append=True)
    ]
    
    # Create dataset using tf.data
    print("\n4. Training model...")
    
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
    prediction_model.save("models/crnn_trained_v2.keras")
    
    # Save the encoder
    import pickle
    with open('models/encoder_v2.pkl', 'wb') as f:
        pickle.dump(encoder, f)
    print("Model and encoder saved.")
    
    # Evaluate on validation set
    print("\n6. Evaluation on validation set:")
    total_correct = 0
    total_cer = 0
    
    for i in range(len(X_val)):
        pred = prediction_model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_predictions(pred, encoder)
        true_text = y_val[i]
        
        if pred_text.lower() == true_text.lower():
            total_correct += 1
        
        cer = calculate_cer(pred_text.lower(), true_text.lower())
        total_cer += cer
    
    word_acc = total_correct / len(X_val) * 100
    avg_cer = total_cer / len(X_val) * 100
    print(f"   Word Accuracy: {total_correct}/{len(X_val)} = {word_acc:.2f}%")
    print(f"   Character Error Rate: {avg_cer:.2f}%")
    
    # Test with beam search too
    print("\n   Testing beam search decoding...")
    total_correct_beam = 0
    for i in range(min(200, len(X_val))):
        pred = prediction_model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_predictions_beam(pred, encoder, beam_width=5)
        true_text = y_val[i]
        
        if pred_text.lower() == true_text.lower():
            total_correct_beam += 1
    
    beam_acc = total_correct_beam / min(200, len(X_val)) * 100
    print(f"   Beam Search Accuracy (200 samples): {total_correct_beam}/200 = {beam_acc:.2f}%")
    
    # Quick test on samples
    print("\n7. Sample predictions:")
    for i in range(min(20, len(X_val))):
        pred = prediction_model.predict(X_val[i:i+1], verbose=0)[0]
        pred_text = decode_predictions(pred, encoder)
        true_text = y_val[i]
        
        is_correct = pred_text.lower() == true_text.lower()
        status = '✓' if is_correct else '✗'
        print(f"   {status} True: '{true_text}' | Pred: '{pred_text}'")
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

