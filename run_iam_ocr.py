"""
Script to run OCR on IAM Words dataset and evaluate results.
"""
import sys
sys.path.insert(0, '/Users/aishu/New projects/acv')

import cv2
import numpy as np
from src.iam_words_loader import load_iam_words_dataset
from src.preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine
from src.evaluation import OCREvaluator


def run_ocr_on_iam_samples(num_samples=50):
    """
    Run OCR on IAM words dataset samples and evaluate.
    
    Args:
        num_samples: Number of samples to process
    """
    print(f"=" * 60)
    print(f"Running OCR on IAM Words Dataset")
    print(f"=" * 60)
    
    # Load IAM words dataset
    iam_root = "/Users/aishu/New projects/acv/data/iam_words/iam_words"
    dataset = load_iam_words_dataset(iam_root, max_samples=num_samples)
    
    print(f"Loaded {len(dataset)} samples")
    
    # Initialize components
    preprocessor = ImagePreprocessor()
    ocr_engine = OCREngine()
    evaluator = OCREvaluator()
    
    # Process samples
    results = []
    for i in range(len(dataset)):
        sample = dataset[i]
        
        # Load image
        img = cv2.imread(sample.image_path)
        if img is None:
            print(f"Warning: Could not load {sample.image_path}")
            continue
        
        # Preprocess
        processed = preprocessor.preprocess(img)
        
        # OCR
        ocr_result = ocr_engine.recognize(processed)
        
        # Evaluate
        evaluator.add_result(ocr_result.text, sample.ground_truth, sample.writer_id)
        
        results.append({
            'word_id': sample.word_id,
            'ground_truth': sample.ground_truth,
            'predicted': ocr_result.text,
            'confidence': ocr_result.confidence
        })
        
        # Print progress every 10 samples
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(dataset)} samples...")
    
    # Print evaluation summary
    print(f"\n" + "=" * 60)
    print(f"EVALUATION SUMMARY")
    print(f"=" * 60)
    evaluator.print_summary()
    
    # Show some examples
    print(f"\n" + "=" * 60)
    print(f"SAMPLE RESULTS (first 10)")
    print(f"=" * 60)
    for r in results[:10]:
        print(f"ID: {r['word_id']}")
        print(f"  Ground Truth: '{r['ground_truth']}'")
        print(f"  Predicted:    '{r['predicted']}'")
        print(f"  Confidence:   {r['confidence']:.2f}%")
        print()
    
    # Style-based metrics (by writer)
    print(f"\n" + "=" * 60)
    print(f"PERFORMANCE BY WRITER")
    print(f"=" * 60)
    style_metrics = evaluator.get_style_based_metrics()
    for writer, metrics in list(style_metrics.items())[:10]:  # Show first 10 writers
        print(f"Writer {writer}: CER={metrics['avg_cer']:.4f}, WER={metrics['avg_wer']:.4f}, Samples={metrics['num_samples']}")
    
    return evaluator, results


if __name__ == "__main__":
    # Run OCR on 50 samples
    evaluator, results = run_ocr_on_iam_samples(num_samples=50)

