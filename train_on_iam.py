"""
Training script for CRNN Handwritten Text Recognition Model.
This script trains the model on the IAM handwritten dataset.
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
from src.crnn_model import CharacterEncoder


class CRNNTrainer:
    """Trainer class for CRNN model."""
    
    def __init__(self, input_height: int = 32, input_width: int = 200):
        self.input_height = input_height
        self.input_width = input_width
        self.encoder = CharacterEncoder()
        self.model = self._build_model()
        
    def _build_model(self):
        """Build the CRNN model."""
        num_classes = self.encoder.num_classes
        
        # Input
        input_img = layers.Input(shape=(self.input_height, self.input_width, 1))
        x = input_img
        
        # CNN (Feature extraction)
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
        
        # Reshape for RNN
        new_shape = (-1, x.shape[-1] * x.shape[-3])
        x = layers.Reshape(new_shape)(x)
        
        # Bidirectional LSTM
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
        
        # Output
        x = layers.Dense(num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs=input_img, outputs=x)
        
        # Use CTC loss
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=self._ctc_loss,
            metrics=['accuracy']
        )
        
        return model
    
    def _ctc_loss(self, y_true, y_pred):
        """CTC loss function."""
        # For simplicity, we'll use categorical crossentropy first
        # CTC requires special handling with beam search decoding
        return keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for the model."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Resize
        resized = cv2.resize(gray, (self.input_width, self.input_height))
        
        # Normalize
        normalized = resized.astype('float32') / 255.0
        
        # Add channel dimension
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
        
        return normalized
    
    def load_iam_training_data(self, iam_root: str, max_samples: int = None, train_ratio: float = 0.9) -> Tuple[List[np.ndarray], List[str], List[np.ndarray], List[str]]:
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
        
        # Load images
        train_images = []
        train_texts = []
        
        print("Loading training images...")
        for i, sample in enumerate(train_samples):
            if i % 1000 == 0:
                print(f"  Loading training: {i}/{len(train_samples)}")
            
            img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Resize to fixed width while maintaining aspect ratio
                img_resized = cv2.resize(img, (self.input_width, self.input_height))
                train_images.append(img_resized)
                train_texts.append(sample.ground_truth)
        
        val_images = []
        val_texts = []
        
        print("Loading validation images...")
        for i, sample in enumerate(val_samples):
            if i % 500 == 0:
                print(f"  Loading validation: {i}/{len(val_samples)}")
            
            img = cv2.imread(sample.image_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img_resized = cv2.resize(img, (self.input_width, self.input_height))
                val_images.append(img_resized)
                val_texts.append(sample.ground_truth)
        
        print(f"Loaded {len(train_images)} training images and {len(val_images)} validation images")
        
        return train_images, train_texts, val_images, val_texts
    
    def train_on_iam(self, num_epochs: int = 20, batch_size: int = 32, max_samples: int = None):
        """Train the model on IAM handwritten dataset."""
        print("=" * 60)
        print("Training CRNN Model on IAM Handwritten Dataset")
        print("=" * 60)
        
        # Load IAM dataset
        iam_root = "/Users/aishu/New projects/acv/data/iam_words/iam_words"
        train_images, train_texts, val_images, val_texts = self.load_iam_training_data(
            iam_root, max_samples=max_samples
        )
        
        if len(train_images) == 0:
            print("Error: No training images loaded!")
            return
        
        # Encode labels
        encoded_labels = []
        for text in train_texts:
            encoded = self.encoder.encode(text)
            # Pad to fixed length
            padded = np.zeros(20, dtype=np.int32)
            padded[:len(encoded)] = encoded[:20]
            encoded_labels.append(padded)
        
        # Prepare data
        X_train = np.array([self.preprocess_image(img) for img in train_images])
        y_train = np.array(encoded_labels)
        
        # Prepare validation data
        val_encoded_labels = []
        for text in val_texts:
            encoded = self.encoder.encode(text)
            padded = np.zeros(20, dtype=np.int32)
            padded[:len(encoded)] = encoded[:20]
            val_encoded_labels.append(padded)
        
        X_val = np.array([self.preprocess_image(img) for img in val_images])
        y_val = np.array(val_encoded_labels)
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        
        # Train
        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=num_epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        print("Training complete!")
        
    def evaluate_on_iam(self, num_samples: int = 30):
        """Evaluate the model on IAM handwritten dataset."""
        print("\n" + "=" * 60)
        print(f"Evaluating on IAM Handwritten Dataset ({num_samples} samples)")
        print("=" * 60)
        
        # Load IAM dataset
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
            
            # Preprocess
            processed = self.preprocess_image(img)
            processed = np.expand_dims(processed, axis=0)
            
            # Predict
            predictions = self.model.predict(processed, verbose=0)[0]
            predicted_indices = np.argmax(predictions, axis=-1)
            
            # Decode
            predicted_text = self.encoder.decode(predicted_indices)
            
            # Compare (case-insensitive)
            is_correct = predicted_text.lower() == sample.ground_truth.lower()
            if is_correct:
                correct += 1
            
            results.append({
                'true': sample.ground_truth,
                'predicted': predicted_text,
                'correct': is_correct
            })
            
            status = '✓' if is_correct else '✗'
            print(f"True: {sample.ground_truth:20s} | Pred: {predicted_text:20s} | {status}")
        
        accuracy = correct / len(results) * 100
        print(f"\n{'='*60}")
        print(f"Accuracy: {correct}/{len(results)} = {accuracy:.1f}%")
        print(f"{'='*60}")
        
        return results
    
    def predict(self, image: np.ndarray) -> str:
        """Predict text from image."""
        processed = self.preprocess_image(image)
        processed = np.expand_dims(processed, axis=0)
        
        predictions = self.model.predict(processed, verbose=0)[0]
        predicted_indices = np.argmax(predictions, axis=-1)
        
        return self.encoder.decode(predicted_indices)


def main():
    """Main training function."""
    print("=" * 60)
    print("CRNN Handwritten Text Recognition - Training on IAM Dataset")
    print("=" * 60)
    
    # Create trainer
    trainer = CRNNTrainer(input_height=32, input_width=200)
    
    # Print model summary
    trainer.model.summary()
    
    # Train on IAM dataset (use max_samples=None to train on all available data)
    # Start with a smaller number for quick testing, then increase for better results
    trainer.train_on_iam(num_epochs=10, batch_size=32, max_samples=5000)
    
    # Evaluate
    trainer.evaluate_on_iam(num_samples=50)
    
    # Save model
    model_path = "/Users/aishu/New projects/acv/models/crnn_iam_trained.keras"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    trainer.model.save(model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()

