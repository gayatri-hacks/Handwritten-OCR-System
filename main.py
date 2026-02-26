#!/usr/bin/env python3
"""
Handwritten OCR System - Main Entry Point
Provides command-line interface for the OCR system.
"""
import os
import sys
import argparse
import cv2
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine
from src.evaluation import OCREvaluator
from src.error_analysis import ErrorAnalyzer
from src.data_loader import HandwritingDataset, create_synthetic_handwriting
from src.utils import ensure_dir, display_image


def process_single_image(image_path, output_dir=None, show_result=True):
    """
    Process a single image with OCR.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save results (optional)
        show_result: Whether to display the result
    """
    print(f"Processing: {image_path}")
    
    # Load and preprocess
    preprocessor = ImagePreprocessor()
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    processed = preprocessor.preprocess(img)
    
    # OCR
    ocr_engine = OCREngine()
    result = ocr_engine.recognize(processed)
    
    # Display results
    print(f"\n{'='*50}")
    print(f"OCR Results for: {os.path.basename(image_path)}")
    print(f"{'='*50}")
    print(f"Recognized Text:\n{result.text}")
    print(f"\nConfidence: {result.confidence:.2f}%")
    print(f"Words Found: {len(result.words)}")
    
    # Save output if requested
    if output_dir:
        ensure_dir(output_dir)
        output_path = os.path.join(output_dir, f"result_{os.path.basename(image_path)}")
        cv2.imwrite(output_path, processed)
        print(f"\nPreprocessed image saved to: {output_path}")
    
    return result


def evaluate_dataset(dataset_path, ground_truth_file=None):
    """
    Evaluate OCR on a dataset.
    
    Args:
        dataset_path: Path to dataset directory
        ground_truth_file: Path to ground truth JSON file
    """
    print(f"Evaluating dataset: {dataset_path}")
    
    # Load dataset
    dataset = HandwritingDataset(dataset_path, ground_truth_file)
    
    if len(dataset) == 0:
        print("No samples found in dataset!")
        return
    
    print(f"Found {len(dataset)} samples")
    print(f"Styles: {dataset.get_styles()}")
    
    # Initialize components
    preprocessor = ImagePreprocessor()
    ocr_engine = OCREngine()
    evaluator = OCREvaluator()
    error_analyzer = ErrorAnalyzer()
    
    # Process each sample
    results = []
    for i, sample in enumerate(dataset):
        print(f"\nProcessing sample {i+1}/{len(dataset)}: {sample.image_path}")
        
        # Load and preprocess
        img = dataset.get_sample_image(i)
        processed = preprocessor.preprocess(img)
        
        # OCR
        result = ocr_engine.recognize(processed)
        
        # Evaluate
        evaluator.add_result(result.text, sample.ground_truth, sample.style)
        error_analyzer.analyze_errors(result.text, sample.ground_truth, sample.style)
        
        print(f"  Ground Truth: {sample.ground_truth}")
        print(f"  Predicted:   {result.text[:50]}...")
        
        results.append(result)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    evaluator.print_summary()
    
    print("\n" + "="*60)
    print("ERROR ANALYSIS")
    print("="*60)
    print(error_analyzer.generate_report())
    
    return evaluator, error_analyzer


def create_test_samples(output_dir, num_samples=10):
    """
    Create synthetic test samples.
    
    Args:
        output_dir: Directory to save samples
        num_samples: Number of samples to create
    """
    ensure_dir(output_dir)
    
    dataset = HandwritingDataset(output_dir)
    dataset.create_sample_data(output_dir, num_samples)
    
    print(f"Created {num_samples} test samples in {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Handwritten OCR System for Text Recognition',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single image
  python main.py --input image.png
  
  # Evaluate a dataset
  python main.py --dataset data/test_samples --ground-truth annotations.json
  
  # Create test samples
  python main.py --create-samples --output data/test_samples
  
  # Process with output directory
  python main.py --input image.png --output results/
        """
    )
    
    parser.add_argument('--input', '-i', 
                       help='Input image file')
    parser.add_argument('--output', '-o', 
                       help='Output directory for results')
    parser.add_argument('--dataset', '-d',
                       help='Dataset directory for evaluation')
    parser.add_argument('--ground-truth', '-g',
                       help='Ground truth JSON file for dataset')
    parser.add_argument('--create-samples',
                       action='store_true',
                       help='Create synthetic test samples')
    parser.add_argument('--num-samples', '-n', type=int, default=10,
                       help='Number of samples to create')
    
    args = parser.parse_args()
    
    # Handle different modes
    if args.create_samples:
        output_dir = args.output or 'data/test_samples'
        create_test_samples(output_dir, args.num_samples)
        
    elif args.dataset:
        evaluate_dataset(args.dataset, args.ground_truth)
        
    elif args.input:
        process_single_image(args.input, args.output)
        
    else:
        parser.print_help()
        print("\n" + "="*60)
        print("Handwritten OCR System")
        print("="*60)
        print("Use --input to process a single image")
        print("Use --dataset to evaluate on a dataset")
        print("Use --create-samples to generate test data")


if __name__ == "__main__":
    main()

