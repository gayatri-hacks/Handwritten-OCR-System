"""
Training script for CRNN Handwritten Text Recognition Model.
This script trains the model on synthetic data and then evaluates on IAM dataset.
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
    
    def create_synthetic_data(self, num_samples: int = 5000) -> Tuple[List[np.ndarray], List[str]]:
        """Create synthetic training data using simple text rendering."""
        from PIL import Image, ImageDraw, ImageFont
        
        print(f"Creating {num_samples} synthetic training samples...")
        
        images = []
        texts = []
        
        # Common English words
        sample_texts = [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
            "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
            "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
            "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
            "hello", "world", "machine", "learning", "deep", "neural", "network",
            "computer", "vision", "artificial", "intelligence", "data", "science",
            "move", "stop", "from", "life", "more", "meeting", "made", "labour",
            "nominating", "gaitskell", "peers", "any", "attack", "leader", "party",
            "election", "government", "british", "parliament", "political", "debate"
        ]
        
        # Try different fonts
        font_paths = [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Arial.ttc", 
            "/Library/Fonts/Times New Roman.ttf",
        ]
        
        for i in range(num_samples):
            text = sample_texts[i % len(sample_texts)]
            
            # Create image with varying sizes
            width = len(text) * 15 + 20
            height = 32
            
            img = Image.new('L', (width, height), color=255)
            draw = ImageDraw.Draw(img)
            
            # Try font
            try:
                font = ImageFont.truetype(font_paths[i % len(font_paths)], 18)
            except:
                font = ImageFont.load_default()
            
            # Draw text
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            x = max(2, (width - text_width) // 2)
            y = max(2, (height - text_height) // 2)
            draw.text((x, y), text, fill=0, font=font)
            
            # Convert to numpy
            img_array = np.array(img)
            
            # Resize to fixed width
            img_array = cv2.resize(img_array, (self.input_width, self.input_height))
            
            # Add random noise
            if np.random.random() > 0.3:
                noise = np.random.normal(0, 10, img_array.shape).astype(np.uint8)
                img_array = cv2.add(img_array, noise)
            
            # Random dilation/erosion
            if np.random.random() > 0.5:
                kernel = np.ones((2, 2), np.uint8)
                if np.random.random() > 0.5:
                    img_array = cv2.dilate(img_array, kernel, iterations=1)
                else:
                    img_array = cv2.erode(img_array, kernel, iterations=1)
            
            images.append(img_array)
            texts.append(text)
        
        return images, texts
    
    def train(self, num_epochs: int = 20, batch_size: int = 32):
        """Train the model."""
        print("=" * 60)
        print("Training CRNN Model")
        print("=" * 60)
        
        # Create synthetic training data
        images, texts = self.create_synthetic_data(5000)
        
        # Encode labels
        encoded_labels = []
        for text in texts:
            encoded = self.encoder.encode(text)
            # Pad to fixed length
            padded = np.zeros(20, dtype=np.int32)
            padded[:len(encoded)] = encoded[:20]
            encoded_labels.append(padded)
        
        # Prepare data
        X = np.array([self.preprocess_image(img) for img in images])
        y = np.array(encoded_labels)
        
        # Split
        split = int(0.9 * len(X))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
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
    print("CRNN Handwritten Text Recognition - Training")
    print("=" * 60)
    
    # Create trainer
    trainer = CRNNTrainer(input_height=32, input_width=200)
    
    # Print model summary
    trainer.model.summary()
    
    # Train
    trainer.train(num_epochs=10, batch_size=32)
    
    # Evaluate
    trainer.evaluate_on_iam(num_samples=30)
    
    # Save model
    model_path = "/Users/aishu/New projects/acv/models/crnn_handwritten.keras"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    trainer.model.save(model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()

