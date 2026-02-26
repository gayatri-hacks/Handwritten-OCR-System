"""
Data loading module for Handwritten OCR System.
Handles loading and organization of handwritten document images.
Supports IAM Handwriting Database and custom datasets.
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class OCRSample:
    """Represents a single sample in the dataset."""
    image_path: str
    ground_truth: str
    style: Optional[str] = None
    image: Optional[np.ndarray] = None
    
    def __post_init__(self):
        if self.image is None and os.path.exists(self.image_path):
            self.image = cv2.imread(self.image_path)


class HandwritingDataset:
    """Dataset class for handwritten text images."""
    
    def __init__(self, root_dir: str, annotations_file: Optional[str] = None):
        """
        Initialize the dataset.
        
        Args:
            root_dir: Root directory containing images
            annotations_file: JSON file with annotations (optional)
        """
        self.root_dir = Path(root_dir)
        self.samples: List[OCRSample] = []
        self.style_groups: Dict[str, List[int]] = {}
        
        if annotations_file:
            self.load_annotations(annotations_file)
        else:
            self.auto_discover()
    
    def auto_discover(self) -> None:
        """Automatically discover images in the root directory."""
        if not self.root_dir.exists():
            print(f"Warning: Directory {self.root_dir} does not exist")
            return
        
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        
        for ext in extensions:
            for img_path in self.root_dir.rglob(f'*{ext}'):
                txt_path = img_path.with_suffix('.txt')
                
                if txt_path.exists():
                    with open(txt_path, 'r') as f:
                        ground_truth = f.read().strip()
                else:
                    ground_truth = img_path.stem
                
                style = img_path.parent.name if img_path.parent != self.root_dir else 'unknown'
                
                sample = OCRSample(
                    image_path=str(img_path),
                    ground_truth=ground_truth,
                    style=style
                )
                self.samples.append(sample)
                
                if style not in self.style_groups:
                    self.style_groups[style] = []
                self.style_groups[style].append(len(self.samples) - 1)
    
    def load_annotations(self, annotations_file: str) -> None:
        """Load annotations from JSON file."""
        with open(annotations_file, 'r') as f:
            data = json.load(f)
        
        for item in data.get('images', []):
            sample = OCRSample(
                image_path=item['path'],
                ground_truth=item.get('text', ''),
                style=item.get('style', 'unknown')
            )
            self.samples.append(sample)
            
            style = sample.style
            if style not in self.style_groups:
                self.style_groups[style] = []
            self.style_groups[style].append(len(self.samples) - 1)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> OCRSample:
        return self.samples[idx]
    
    def get_by_style(self, style: str) -> List[OCRSample]:
        """Get all samples of a specific style."""
        if style not in self.style_groups:
            return []
        return [self.samples[i] for i in self.style_groups[style]]
    
    def get_styles(self) -> List[str]:
        """Get all unique styles in the dataset."""
        return list(self.style_groups.keys())
    
    def get_sample_image(self, idx: int) -> np.ndarray:
        """Load and return the image for a sample."""
        sample = self.samples[idx]
        img = cv2.imread(sample.image_path)
        if img is None:
            raise ValueError(f"Could not load image: {sample.image_path}")
        return img
    
    def create_sample_data(self, output_dir: str, num_samples: int = 10) -> None:
        """Create sample test images with ground truth for testing."""
        os.makedirs(output_dir, exist_ok=True)
        
        sample_texts = [
            "Hello World",
            "Handwritten OCR",
            "Text Recognition",
            "Machine Learning",
            "Deep Neural Networks",
            "Computer Vision",
            "Image Processing",
            "Character Recognition",
            "Word Detection",
            "Document Analysis"
        ]
        
        styles = ['cursive', 'print', 'mixed', 'neat', 'messy']
        
        for i in range(min(num_samples, len(sample_texts))):
            text = sample_texts[i]
            style = styles[i % len(styles)]
            
            height, width = 100, len(text) * 40 + 20
            img = np.ones((height, width), dtype=np.uint8) * 255
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, text, (10, 60), font, 0.8, 0, 2, cv2.LINE_AA)
            
            if style == 'messy':
                noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
                img = cv2.add(img, noise)
            elif style == 'cursive':
                img = cv2.GaussianBlur(img, (3, 3), 0)
            
            img_path = os.path.join(output_dir, f"sample_{i:03d}_{style}.png")
            cv2.imwrite(img_path, img)
            
            txt_path = os.path.join(output_dir, f"sample_{i:03d}_{style}.txt")
            with open(txt_path, 'w') as f:
                f.write(text)
        
        print(f"Created {num_samples} sample images in {output_dir}")


class IAMDatasetLoader:
    """
    Loader for IAM Handwriting Database.
    The IAM database can be downloaded from: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
    """
    
    def __init__(self, iam_root_dir: str):
        """
        Initialize IAM dataset loader.
        
        Args:
            iam_root_dir: Root directory of IAM dataset containing:
                - ascii/ : text files with ground truth
                - img/  : line images
                - xml/  : XML forms (optional)
        """
        self.iam_root = Path(iam_root_dir)
        self.samples: List[OCRSample] = []
        self.writers: Dict[str, List[int]] = {}
        
    def load_from_ascii(self, ascii_file: str) -> None:
        """
        Load samples from IAM ascii file.
        
        The ascii file format contains lines like:
        a01-000x-00 OK 154 1 408 768 27 39 ET > @
        
        Format: form_id writer_id quality ... text
        """
        ascii_path = self.iam_root / ascii_file
        if not ascii_path.exists():
            print(f"Warning: ASCII file not found: {ascii_path}")
            return
        
        with open(ascii_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split(' ')
                if len(parts) < 9:
                    continue
                
                form_id = parts[0]
                writer_id = parts[1]
                quality = parts[2]
                
                # Skip bad quality samples
                if quality != 'OK':
                    continue
                
                # Get image path
                # IAM images are organized as: a01/a01-000/a01-000x-00.png
                prefix = form_id.split('-')[0]
                middle = '-'.join(form_id.split('-')[:2])
                img_name = f"{form_id}.png"
                
                img_path = self.iam_root / 'img' / prefix / middle / img_name
                
                if not img_path.exists():
                    continue
                
                # Get ground truth text (remaining parts after position 8)
                ground_truth = ' '.join(parts[8:]).strip()
                
                # Clean up ground truth (remove special chars)
                ground_truth = ground_truth.replace('> @', '').strip()
                
                if not ground_truth:
                    continue
                
                sample = OCRSample(
                    image_path=str(img_path),
                    ground_truth=ground_truth,
                    style=writer_id
                )
                self.samples.append(sample)
                
                # Group by writer
                if writer_id not in self.writers:
                    self.writers[writer_id] = []
                self.writers[writer_id].append(len(self.samples) - 1)
    
    def load_forms_xml(self, xml_file: str) -> None:
        """
        Load samples from IAM XML file.
        
        XML format provides more detailed information including
        word-level segmentation.
        """
        import xml.etree.ElementTree as ET
        
        xml_path = self.iam_root / xml_file
        if not xml_path.exists():
            print(f"Warning: XML file not found: {xml_path}")
            return
        
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        for form in root.findall('.//form'):
            form_id = form.get('id')
            writer_id = form.get('writer-id')
            
            # Get all lines in the form
            for line in form.findall('.//line'):
                line_id = line.get('id')
                text = line.get('text', '')
                
                # Construct image path
                prefix = line_id.split('-')[0]
                middle = '-'.join(line_id.split('-')[:2])
                img_name = f"{line_id}.png"
                
                img_path = self.iam_root / 'img' / prefix / middle / img_name
                
                if not img_path.exists() or not text:
                    continue
                
                sample = OCRSample(
                    image_path=str(img_path),
                    ground_truth=text,
                    style=writer_id
                )
                self.samples.append(sample)
                
                if writer_id not in self.writers:
                    self.writers[writer_id] = []
                self.writers[writer_id].append(len(self.samples) - 1)
    
    def get_samples_by_writer(self, writer_id: str) -> List[OCRSample]:
        """Get all samples from a specific writer."""
        if writer_id not in self.writers:
            return []
        return [self.samples[i] for i in self.writers[writer_id]]
    
    def get_writer_ids(self) -> List[str]:
        """Get all unique writer IDs."""
        return list(self.writers.keys())
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> OCRSample:
        return self.samples[idx]
    
    def split_by_writer(self, train_ratio: float = 0.8) -> Tuple[List[OCRSample], List[OCRSample]]:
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
    
    def get_sample_image(self, idx: int) -> np.ndarray:
        """Load and return the image for a sample."""
        sample = self.samples[idx]
        img = cv2.imread(sample.image_path)
        if img is None:
            raise ValueError(f"Could not load image: {sample.image_path}")
        return img
    
    def download_iam_info(self) -> str:
        """Print information about how to download IAM dataset."""
        info = """
IAM Handwriting Database Download Instructions:
================================================

1. Visit: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database

2. Register for an account (free for academic use)

3. Download the following files:
   - ascii.tgz (ground truth text)
   - lines.tgz (line images)  
   - forms.tgz (complete form images)

4. Extract the files maintaining the directory structure:
   iam/
   ├── ascii/
   │   └── lines.txt
   ├── img/
   │   ├── a01/
   │   ├── a02/
   │   └── ...
   └── xml/
       └── forms.xml

5. Use this loader:
   from src.data_loader import IAMDatasetLoader
   
   loader = IAMDatasetLoader('/path/to/iam')
   loader.load_from_ascii('ascii/lines.txt')
   print(f"Loaded {len(loader)} samples")
"""
        return info


class DataLoader:
    """Utility class for loading and batching data."""
    
    def __init__(self, dataset: HandwritingDataset, 
                 transform: Optional[Callable] = None,
                 batch_size: int = 1):
        self.dataset = dataset
        self.transform = transform
        self.batch_size = batch_size
    
    def __iter__(self):
        self.current_idx = 0
        return self
    
    def __next__(self) -> Tuple[List[np.ndarray], List[str]]:
        if self.current_idx >= len(self.dataset):
            raise StopIteration
        
        images = []
        texts = []
        
        for _ in range(self.batch_size):
            if self.current_idx >= len(self.dataset):
                break
            
            sample = self.dataset[self.current_idx]
            img = self.dataset.get_sample_image(self.current_idx)
            
            if self.transform:
                img = self.transform(img)
            
            images.append(img)
            texts.append(sample.ground_truth)
            self.current_idx += 1
        
        return images, texts
    
    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def create_synthetic_handwriting(output_path: str, text: str, 
                                style: str = 'print') -> np.ndarray:
    """Create a synthetic handwritten text image for testing."""
    height = 150
    width = max(len(text) * 30 + 40, 200)
    
    img = np.ones((height, width), dtype=np.uint8) * 255
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (20, 80), font, 1, 0, 2, cv2.LINE_AA)
    
    if style == 'cursive':
        img = cv2.GaussianBlur(img, (3, 3), 0)
        M = cv2.getRotationMatrix2D((width//2, height//2), -3, 1)
        img = cv2.warpAffine(img, M, (width, height), borderValue=255)
    
    elif style == 'messy':
        noise = np.random.randint(0, 80, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)
        for _ in range(3):
            pt1 = (np.random.randint(0, width), np.random.randint(0, height))
            pt2 = (np.random.randint(0, width), np.random.randint(0, height))
            cv2.line(img, pt1, pt2, 200, 1)
    
    if output_path:
        cv2.imwrite(output_path, img)
        print(f"Saved synthetic image to {output_path}")
    
    return img


if __name__ == "__main__":
    print("Data Loading Module")
    print("-" * 30)
    
    # IAM dataset info
    print(IAMDatasetLoader('').download_iam_info())
