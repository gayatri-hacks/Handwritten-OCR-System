"""
Utility functions for the Handwritten OCR System.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import cv2


def ensure_dir(path: str) -> None:
    """Ensure directory exists, create if not."""
    os.makedirs(path, exist_ok=True)


def load_image(path: str) -> np.ndarray:
    """Load an image from file path."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image from {path}")
    return img


def save_image(img: np.ndarray, path: str) -> None:
    """Save an image to file path."""
    cv2.imwrite(path, img)


def display_image(img: np.ndarray, title: str = "Image", cmap: Optional[str] = None) -> None:
    """Display an image using matplotlib."""
    if len(img.shape) == 2:
        plt.imshow(img, cmap=cmap or 'gray')
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.imshow(img_rgb)
    plt.title(title)
    plt.axis('off')
    plt.show()


def display_comparison(images: List[Tuple[np.ndarray, str]], figsize: Tuple[int, int] = (15, 10)) -> None:
    """Display multiple images side by side with titles."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    
    for ax, (img, title) in zip(axes, images):
        if len(img.shape) == 2:
            ax.imshow(img, cmap='gray')
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        ax.set_title(title)
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


def get_image_files(directory: str, extensions: List[str] = None) -> List[str]:
    """Get all image files from a directory."""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    image_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                image_files.append(os.path.join(root, file))
    
    return sorted(image_files)


def calculate_image_stats(img: np.ndarray) -> Dict:
    """Calculate basic statistics of an image."""
    return {
        'shape': img.shape,
        'dtype': str(img.dtype),
        'min': float(np.min(img)),
        'max': float(np.max(img)),
        'mean': float(np.mean(img)),
        'std': float(np.std(img))
    }


def resize_image(img: np.ndarray, target_size: Tuple[int, int], keep_aspect_ratio: bool = True) -> np.ndarray:
    """Resize image to target size."""
    if keep_aspect_ratio:
        h, w = img.shape[:2]
        target_w, target_h = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Pad to target size
        result = np.zeros((target_h, target_w), dtype=img.dtype)
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return result
    else:
        return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


def text_to_binary(text: str) -> np.ndarray:
    """Convert text to binary image for testing."""
    # Create a simple binary representation
    height, width = 100, len(text) * 30
    img = np.ones((height, width), dtype=np.uint8) * 255
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (10, 60), font, 1, 0, 2, cv2.LINE_AA)
    
    return img

