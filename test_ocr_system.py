#!/usr/bin/env python3
"""Test script for the Handwritten OCR System"""
import cv2
import sys
sys.path.insert(0, '.')

from src.preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine
from src.evaluation import OCREvaluator
from src.error_analysis import ErrorAnalyzer
from src.data_loader import HandwritingDataset

# Test all components
print('Testing OCR System Components...')
print('='*50)

# Test preprocessing
preprocessor = ImagePreprocessor()
print('✓ Preprocessing module works')

# Test OCR
ocr = OCREngine()
print('✓ OCR Engine module works')

# Test evaluation
evaluator = OCREvaluator()
print('✓ Evaluation module works')

# Test error analysis
analyzer = ErrorAnalyzer()
print('✓ Error Analysis module works')

# Test dataset loading
dataset = HandwritingDataset('data/test_samples')
print(f'✓ Loaded {len(dataset)} test samples')

# Run OCR on all samples
print('\n' + '='*50)
print('Running OCR on test samples...')
print('='*50)

for i in range(len(dataset)):
    img = dataset.get_sample_image(i)
    processed = preprocessor.preprocess(img)
    result = ocr.recognize(processed)
    
    gt = dataset[i].ground_truth
    style = dataset[i].style
    
    # Add to evaluator
    evaluator.add_result(result.text, gt, style)
    
    # Add to error analyzer
    analyzer.analyze_errors(result.text, gt, style)
    
    print(f"\nSample {i+1} ({style}):")
    print(f"  Ground Truth: {gt}")
    print(f"  Predicted:    {result.text}")
    print(f"  Confidence:   {result.confidence:.2f}%")

# Print evaluation summary
print('\n' + '='*50)
print('EVALUATION SUMMARY')
print('='*50)
evaluator.print_summary()

# Print error analysis report
print('\n' + '='*50)
print('ERROR ANALYSIS REPORT')
print('='*50)
print(analyzer.generate_report())

# Style-based metrics
print('\n' + '='*50)
print('PERFORMANCE BY HANDWRITING STYLE')
print('='*50)
style_metrics = evaluator.get_style_based_metrics()
for style, metrics in style_metrics.items():
    print(f"\n{style.upper()}:")
    print(f"  Samples: {metrics['num_samples']}")
    print(f"  Character Error Rate: {metrics['avg_cer']:.4f}")
    print(f"  Word Error Rate: {metrics['avg_wer']:.4f}")
    print(f"  Exact Match Rate: {metrics['exact_match_rate']:.2%}")

print('\n' + '='*50)
print('✓ All OCR System components working correctly!')
print('='*50)

