"""
IAM Words Dataset Loader for Handwritten OCR System.
Handles the IAM words dataset (word-level images with ground truth).
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class IAMWordSample:
    """Represents a single word sample in the IAM words dataset."""
    word_id: str
    image_path: str
    ground_truth: str
    quality: str  # 'ok' or 'er'
    writer_id: str


class IAMWordsDatasetLoader:
    """
    Loader for IAM Handwriting Database - Words dataset.
    
    The dataset contains:
    - words.txt: Ground truth file with word information
    - words/: Directory containing word images organized by prefix (a01, a02, etc.)
    """
    
    def __init__(self, root_dir: str, max_samples: Optional[int] = None):
        """
        Initialize the IAM Words dataset loader.
        
        Args:
            root_dir: Root directory containing words.txt and words/ folder
            max_samples: Maximum number of samples to load (None for all)
        """
        self.root_dir = Path(root_dir)
        self.words_file = self.root_dir / 'words.txt'
        self.images_dir = self.root_dir / 'words'
        self.samples: List[IAMWordSample] = []
        self.writers: Dict[str, List[int]] = {}
        
        if not self.words_file.exists():
            raise FileNotFoundError(f"Words file not found: {self.words_file}")
        
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        
        self.load_samples(max_samples)
    
    def load_samples(self, max_samples: Optional[int] = None) -> None:
        """Load samples from the words.txt file."""
        print(f"Loading IAM words dataset from {self.words_file}...")
        
        with open(self.words_file, 'r') as f:
            lines = f.readlines()
        
        count = 0
        for line in lines:
            line = line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            # Parse the line
            # Format: a01-000u-00-00 ok 154 408 768 27 51 AT A
            parts = line.split()
            
            if len(parts) < 9:
                continue
            
            word_id = parts[0]
            quality = parts[1]
            
            # Skip errors (bad segmentation)
            if quality != 'ok':
                continue
            
            # Extract writer ID from word_id (e.g., a01-000u -> 000u)
            try:
                writer_id = '-'.join(word_id.split('-')[:2])
            except:
                continue
            
            # Get ground truth (last field after grammatical tag)
            # The format is: word_id quality graylevel num_components x y w h tag transcription
            # Transcription is everything after position 8
            ground_truth = ' '.join(parts[8:]).strip()
            
            # Skip empty transcriptions
            if not ground_truth:
                continue
            
            # Construct image path
            # IAM words are organized as: words/a01/a01-000u/a01-000u-00-00.png
            prefix = word_id.split('-')[0]
            middle = '-'.join(word_id.split('-')[:2])
            img_name = f"{word_id}.png"
            
            img_path = self.images_dir / prefix / middle / img_name
            
            if not img_path.exists():
                continue
            
            sample = IAMWordSample(
                word_id=word_id,
                image_path=str(img_path),
                ground_truth=ground_truth,
                quality=quality,
                writer_id=writer_id
            )
            
            self.samples.append(sample)
            
            # Group by writer
            if writer_id not in self.writers:
                self.writers[writer_id] = []
            self.writers[writer_id].append(len(self.samples) - 1)
            
            count += 1
            
            # Limit samples if specified
            if max_samples and count >= max_samples:
                break
        
        print(f"Loaded {len(self.samples)} word samples from {len(self.writers)} writers")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> IAMWordSample:
        return self.samples[idx]
    
    def get_sample_image(self, idx: int) -> np.ndarray:
        """Load and return the image for a sample."""
        sample = self.samples[idx]
        img = cv2.imread(sample.image_path)
        if img is None:
            raise ValueError(f"Could not load image: {sample.image_path}")
        return img
    
    def get_samples_by_writer(self, writer_id: str) -> List[IAMWordSample]:
        """Get all samples from a specific writer."""
        if writer_id not in self.writers:
            return []
        return [self.samples[i] for i in self.writers[writer_id]]
    
    def get_writer_ids(self) -> List[str]:
        """Get all unique writer IDs."""
        return list(self.writers.keys())
    
    def get_random_samples(self, num_samples: int = 10, seed: int = 42) -> List[IAMWordSample]:
        """Get random samples from the dataset."""
        np.random.seed(seed)
        indices = np.random.choice(len(self.samples), size=num_samples, replace=False)
        return [self.samples[i] for i in indices]
    
    def split_by_writer(self, train_ratio: float = 0.8) -> Tuple[List[IAMWordSample], List[IAMWordSample]]:
        """
        Split dataset by writers (ensuring same writer doesn't appear in both sets).
        
        Args:
            train_ratio: Ratio of training samples
            
        Returns:
            (train_samples, test_samples)
        """
        train_samples = []
        test_samples = []
        
        for writer_id, indices in self.writers.items():
            writer_samples = [self.samples[i] for i in indices]
            
            # Split this writer's samples
            split_idx = int(len(writer_samples) * train_ratio)
            train_samples.extend(writer_samples[:split_idx])
            test_samples.extend(writer_samples[split_idx:])
        
        return train_samples, test_samples
    
    def get_sample_paths_and_labels(self, num_samples: int = 100) -> Tuple[List[str], List[str]]:
        """
        Get sample paths and labels for quick iteration.
        
        Args:
            num_samples: Number of samples to return
            
        Returns:
            (list of image paths, list of ground truth texts)
        """
        samples = self.get_random_samples(num_samples)
        paths = [s.image_path for s in samples]
        labels = [s.ground_truth for s in samples]
        return paths, labels


def load_iam_words_dataset(root_dir: str, max_samples: Optional[int] = None) -> IAMWordsDatasetLoader:
    """
    Convenience function to load the IAM words dataset.
    
    Args:
        root_dir: Root directory of the IAM words dataset
        max_samples: Maximum number of samples to load
        
    Returns:
        IAMWordsDatasetLoader instance
    """
    return IAMWordsDatasetLoader(root_dir, max_samples)


if __name__ == "__main__":
    # Test loading IAM words dataset
    print("IAM Words Dataset Loader Test")
    print("-" * 40)
    
    # Path to the extracted IAM words dataset
    iam_root = "/Users/aishu/New projects/acv/data/iam_words/iam_words"
    
    try:
        # Load dataset (limit to 1000 samples for quick testing)
        dataset = load_iam_words_dataset(iam_root, max_samples=1000)
        
        print(f"Total samples: {len(dataset)}")
        print(f"Total writers: {len(dataset.get_writer_ids())}")
        
        # Show a few sample entries
        print("\nSample entries:")
        for i in range(min(5, len(dataset))):
            sample = dataset[i]
            print(f"  {sample.word_id}: '{sample.ground_truth}' (writer: {sample.writer_id})")
        
        # Test getting random samples
        print("\nRandom samples:")
        random_samples = dataset.get_random_samples(5)
        for s in random_samples:
            print(f"  {s.word_id}: '{s.ground_truth}'")
        
        # Test splitting by writer
        train, test = dataset.split_by_writer(train_ratio=0.8)
        print(f"\nTrain/Test split: {len(train)} / {len(test)}")
        
    except Exception as e:
        print(f"Error: {e}")

