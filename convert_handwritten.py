#!/usr/bin/env python3
"""
Inference script to convert handwritten text images to readable text.
Uses the IAM-trained CRNN model.
"""
import os
import sys
import cv2
import numpy as np
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ocr_engine import OCREngine, IAMOCRModel


def preprocess_handwritten_image(image_path: str) -> np.ndarray:
    """
    Preprocess a handwritten image for OCR.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    return img


def convert_handwritten_to_text(image_path: str, model_path: str = None) -> str:
    """
    Convert a handwritten image to text.
    
    Args:
        image_path: Path to the handwritten image
        model_path: Path to trained model (optional)
        
    Returns:
        Recognized text
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Initialize OCR engine with IAM model
    if model_path:
        ocr_engine = OCREngine(use_iam_model=True)
        ocr_engine.set_model_path(model_path)
    else:
        ocr_engine = OCREngine(use_iam_model=True)
    
    # Recognize text
    result = ocr_engine.recognize(img, preprocess=True)
    
    return result.text


def convert_directory(input_dir: str, output_file: str = None, model_path: str = None):
    """
    Convert all handwritten images in a directory to text.
    
    Args:
        input_dir: Directory containing handwritten images
        output_file: Optional file to save results
        model_path: Path to trained model
    """
    # Initialize OCR engine
    if model_path:
        ocr_engine = OCREngine(use_iam_model=True)
        ocr_engine.set_model_path(model_path)
    else:
        ocr_engine = OCREngine(use_iam_model=True)
    
    # Get all image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
    image_files = []
    
    for file in os.listdir(input_dir):
        ext = os.path.splitext(file)[1].lower()
        if ext in image_extensions:
            image_files.append(os.path.join(input_dir, file))
    
    print(f"Found {len(image_files)} images in {input_dir}")
    
    # Process each image
    results = []
    for i, img_path in enumerate(image_files):
        print(f"\n[{i+1}/{len(image_files)}] Processing: {os.path.basename(img_path)}")
        
        try:
            img = cv2.imread(img_path)
            result = ocr_engine.recognize(img, preprocess=True)
            
            print(f"  Recognized: {result.text}")
            print(f"  Confidence: {result.confidence:.2f}%")
            
            results.append({
                'file': os.path.basename(img_path),
                'text': result.text,
                'confidence': result.confidence
            })
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                'file': os.path.basename(img_path),
                'text': '',
                'error': str(e)
            })
    
    # Save results
    if output_file:
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Convert handwritten text images to readable text using IAM-trained model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert a single image
  python convert_handwritten.py --input data/test_samples/sample_000_cursive.png
  
  # Convert with a specific model
  python convert_handwritten.py --input image.png --model models/crnn_iam_trained.keras
  
  # Convert all images in a directory
  python convert_handwritten.py --input-dir data/test_samples --output results.json
        """
    )
    
    parser.add_argument('--input', '-i', 
                       help='Input image file')
    parser.add_argument('--input-dir', '-d',
                       help='Input directory containing images')
    parser.add_argument('--output', '-o',
                       help='Output file for results (JSON format)')
    parser.add_argument('--model', '-m',
                       help='Path to trained Keras model')
    parser.add_argument('--no-tesseract',
                       action='store_true',
                       help='Force use of IAM model (no Tesseract fallback)')
    
    args = parser.parse_args()
    
    if args.input:
        # Single image mode
        print(f"Processing: {args.input}")
        
        try:
            text = convert_handwritten_to_text(args.input, args.model)
            print(f"\n{'='*50}")
            print(f"RESULT: {text}")
            print(f"{'='*50}")
        except Exception as e:
            print(f"Error: {e}")
    
    elif args.input_dir:
        # Directory mode
        convert_directory(args.input_dir, args.output, args.model)
    
    else:
        parser.print_help()
        print("\n" + "="*60)
        print("Handwritten Text to OCR Converter")
        print("="*60)
        print("Use --input to convert a single image")
        print("Use --input-dir to convert all images in a directory")


if __name__ == "__main__":
    main()

