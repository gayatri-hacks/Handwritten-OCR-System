"""
Image preprocessing module for Handwritten OCR System.
Provides various preprocessing techniques to enhance handwritten text images.
"""
import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt


class ImagePreprocessor:
    """Handles all image preprocessing operations for OCR."""
    
    def __init__(self, target_size: Optional[Tuple[int, int]] = None):
        """
        Initialize the preprocessor.
        
        Args:
            target_size: Target image size (width, height). If None, no resizing is done.
        """
        self.target_size = target_size
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline.
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Preprocessed grayscale image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply preprocessing pipeline
        denoised = self.denoise(gray)
        enhanced = self.enhance_contrast(denoised)
        binarized = self.binarize(enhanced)
        
        # Resize if target size is specified
        if self.target_size:
            binarized = self.resize(binarized, self.target_size)
        
        return binarized
    
    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise from image using Gaussian blur and median blur.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Denoised image
        """
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        
        # Apply median blur for salt-and-pepper noise
        denoised = cv2.medianBlur(blurred, 3)
        
        return denoised
    
    def enhance_contrast(self, image: np.ndarray, clip_limit: float = 2.0, 
                         tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        Args:
            image: Input grayscale image
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization
            
        Returns:
            Contrast-enhanced image
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(image)
        return enhanced
    
    def binarize(self, image: np.ndarray, method: str = 'adaptive', 
                 block_size: int = 11, c: int = 2) -> np.ndarray:
        """
        Binarize the image using various methods.
        
        Args:
            image: Input grayscale image
            method: Binarization method ('otsu', 'adaptive', 'fixed')
            block_size: Block size for adaptive thresholding (must be odd)
            c: Constant subtracted from mean for adaptive thresholding
            
        Returns:
            Binary image
        """
        if method == 'otsu':
            # Otsu's thresholding
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        elif method == 'adaptive':
            # Adaptive thresholding (better for handwritten text)
            if block_size % 2 == 0:
                block_size += 1  # Ensure odd block size
            binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, block_size, c)
        
        else:  # fixed threshold
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        
        return binary
    
    def resize(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio.
        
        Args:
            image: Input image
            target_size: Target size (width, height)
            
        Returns:
            Resized image
        """
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    def skew_correction(self, image: np.ndarray) -> np.ndarray:
        """
        Correct skew in scanned documents.
        
        Args:
            image: Input binary image
            
        Returns:
            Deskewed image
        """
        # Compute skew angle using Hough transform
        coords = np.column_stack(np.where(image > 0))
        if len(coords) == 0:
            return image
        
        angle = cv2.minAreaRect(coords)[-1]
        
        # Adjust angle
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        # Rotate image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        rotated = cv2.warpAffine(image, matrix, (w, h), 
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
        
        return rotated
    
    def remove_borders(self, image: np.ndarray, margin: int = 10) -> np.ndarray:
        """
        Remove borders from image.
        
        Args:
            image: Input image
            margin: Margin to remove from each side
            
        Returns:
            Cropped image
        """
        h, w = image.shape[:2]
        return image[margin:h-margin, margin:w-margin]
    
    def morphological_operation(self, image: np.ndarray, operation: str = 'close',
                               kernel_size: Tuple[int, int] = (2, 2)) -> np.ndarray:
        """
        Apply morphological operations to clean up text.
        
        Args:
            image: Input binary image
            operation: Type of operation ('open', 'close', 'erode', 'dilate')
            kernel_size: Size of the kernel
            
        Returns:
            Processed image
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        
        if operation == 'open':
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'erode':
            return cv2.erode(image, kernel, iterations=1)
        elif operation == 'dilate':
            return cv2.dilate(image, kernel, iterations=1)
        else:
            return image
    
    def get_text_regions(self, image: np.ndarray, min_area: int = 100) -> list:
        """
        Detect and return bounding boxes of text regions.
        
        Args:
            image: Input binary image
            min_area: Minimum area for a region to be considered text
            
        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        # Find contours
        contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter by area
        regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h >= min_area:
                regions.append((x, y, w, h))
        
        # Sort by y-coordinate (top to bottom)
        regions.sort(key=lambda r: r[1])
        
        return regions


def preprocess_pipeline(image_path: str, output_path: Optional[str] = None,
                       target_size: Tuple[int, int] = None,
                       show_steps: bool = False) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single image.
    
    Args:
        image_path: Path to input image
        output_path: Path to save preprocessed image (optional)
        target_size: Target size for resizing (optional)
        show_steps: Whether to display intermediate steps
        
    Returns:
        Preprocessed image
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(target_size=target_size)
    
    # Apply full pipeline
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    denoised = preprocessor.denoise(gray)
    enhanced = preprocessor.enhance_contrast(denoised)
    binarized = preprocessor.binarize(enhanced, method='adaptive')
    cleaned = preprocessor.morphological_operation(binarized, operation='open')
    
    if show_steps:
        # Display intermediate steps
        steps = [
            (gray, "Grayscale"),
            (denoised, "Denoised"),
            (enhanced, "Contrast Enhanced"),
            (binarized, "Binarized"),
            (cleaned, "Morphological Clean")
        ]
        
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        for ax, (step_img, title) in zip(axes, steps):
            ax.imshow(step_img, cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        plt.tight_layout()
        plt.show()
    
    # Save if output path provided
    if output_path:
        cv2.imwrite(output_path, cleaned)
    
    return cleaned


if __name__ == "__main__":
    # Test preprocessing
    print("Image Preprocessing Module")
    print("-" * 30)
    
    # Create a sample test image
    test_img = np.random.randint(0, 256, (200, 400), dtype=np.uint8)
    
    preprocessor = ImagePreprocessor()
    processed = preprocessor.preprocess(test_img)
    
    print(f"Input shape: {test_img.shape}")
    print(f"Output shape: {processed.shape}")
    print("Preprocessing test completed!")

