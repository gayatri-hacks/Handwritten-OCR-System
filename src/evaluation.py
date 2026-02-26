"""
Evaluation module for Handwritten OCR System.
Provides metrics for measuring OCR accuracy at character and word levels.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns


class OCREvaluator:
    """Evaluates OCR performance with various metrics."""
    
    def __init__(self):
        """Initialize the evaluator."""
        self.results = []
    
    def add_result(self, predicted: str, ground_truth: str, 
                   style: Optional[str] = None):
        """
        Add a prediction result for evaluation.
        
        Args:
            predicted: Predicted text from OCR
            ground_truth: Ground truth text
            style: Handwriting style (optional)
        """
        result = {
            'predicted': predicted,
            'ground_truth': ground_truth,
            'style': style,
            'char_level': self._compute_character_metrics(predicted, ground_truth),
            'word_level': self._compute_word_metrics(predicted, ground_truth)
        }
        self.results.append(result)
    
    def _compute_character_metrics(self, predicted: str, ground_truth: str) -> Dict:
        """Compute character-level metrics."""
        # Character Error Rate (CER)
        cer = self._calculate_cer(predicted, ground_truth)
        
        # Character Accuracy
        char_accuracy = 1 - cer
        
        # Per-character comparison
        pred_chars = list(predicted)
        gt_chars = list(ground_truth)
        
        errors = self._align_and_compare(pred_chars, gt_chars)
        
        return {
            'cer': cer,
            'accuracy': char_accuracy,
            'errors': errors,
            'predicted_length': len(predicted),
            'ground_truth_length': len(ground_truth)
        }
    
    def _compute_word_metrics(self, predicted: str, ground_truth: str) -> Dict:
        """Compute word-level metrics."""
        pred_words = predicted.split()
        gt_words = ground_truth.split()
        
        # Word Error Rate (WER)
        wer = self._calculate_wer(pred_words, gt_words)
        
        # Word Accuracy
        word_accuracy = 1 - wer
        
        # Exact match accuracy
        exact_match = 1.0 if predicted.strip() == ground_truth.strip() else 0.0
        
        return {
            'wer': wer,
            'accuracy': word_accuracy,
            'exact_match': exact_match,
            'predicted_words': len(pred_words),
            'ground_truth_words': len(gt_words)
        }
    
    def _calculate_cer(self, predicted: str, ground_truth: str) -> float:
        """
        Calculate Character Error Rate using Levenshtein distance.
        
        CER = (Substitutions + Deletions + Insertions) / Total Characters
        """
        if not ground_truth:
            return 1.0 if predicted else 0.0
        
        # Use dynamic programming for edit distance
        m, n = len(predicted), len(ground_truth)
        
        # Create DP table
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Initialize base cases
        for i in range(m + 1):
            dp[i][0] = i  # Delete all characters
        for j in range(n + 1):
            dp[0][j] = j  # Insert all characters
        
        # Fill DP table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if predicted[i-1] == ground_truth[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],    # Delete
                        dp[i][j-1],    # Insert
                        dp[i-1][j-1]   # Substitute
                    )
        
        edit_distance = dp[m][n]
        cer = edit_distance / n
        
        return cer
    
    def _calculate_wer(self, predicted_words: List[str], ground_truth_words: List[str]) -> float:
        """
        Calculate Word Error Rate using edit distance at word level.
        """
        if not ground_truth_words:
            return 1.0 if predicted_words else 0.0
        
        m, n = len(predicted_words), len(ground_truth_words)
        
        # Create DP table
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Initialize base cases
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        # Fill DP table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if predicted_words[i-1] == ground_truth_words[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],
                        dp[i][j-1],
                        dp[i-1][j-1]
                    )
        
        edit_distance = dp[m][n]
        wer = edit_distance / n
        
        return wer
    
    def _align_and_compare(self, pred_chars: List[str], gt_chars: List[str]) -> Dict:
        """
        Align predicted and ground truth characters and identify errors.
        """
        # Simple alignment using edit distance path
        m, n = len(pred_chars), len(gt_chars)
        
        # Create DP table for alignment
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_chars[i-1] == gt_chars[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        # Backtrack to find alignment
        i, j = m, n
        errors = {'substitutions': 0, 'deletions': 0, 'insertions': 0}
        
        while i > 0 or j > 0:
            if i > 0 and j > 0 and pred_chars[i-1] == gt_chars[j-1]:
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
                errors['substitutions'] += 1
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
                errors['deletions'] += 1
                i -= 1
            else:
                errors['insertions'] += 1
                j -= 1
        
        return errors
    
    def get_summary(self) -> Dict:
        """
        Get summary statistics of all evaluations.
        
        Returns:
            Dictionary containing aggregated metrics
        """
        if not self.results:
            return {}
        
        # Calculate average metrics
        avg_cer = np.mean([r['char_level']['cer'] for r in self.results])
        avg_wer = np.mean([r['word_level']['wer'] for r in self.results])
        
        # Calculate accuracy
        avg_char_acc = np.mean([r['char_level']['accuracy'] for r in self.results])
        avg_word_acc = np.mean([r['word_level']['accuracy'] for r in self.results])
        exact_match_rate = np.mean([r['word_level']['exact_match'] for r in self.results])
        
        # Aggregate errors
        total_errors = {'substitutions': 0, 'deletions': 0, 'insertions': 0}
        for r in self.results:
            for error_type in total_errors:
                total_errors[error_type] += r['char_level']['errors'][error_type]
        
        return {
            'num_samples': len(self.results),
            'character_error_rate': avg_cer,
            'word_error_rate': avg_wer,
            'character_accuracy': avg_char_acc,
            'word_accuracy': avg_word_acc,
            'exact_match_rate': exact_match_rate,
            'total_errors': total_errors,
            'avg_confidence': np.mean([r['char_level']['accuracy'] * 100 for r in self.results])
        }
    
    def get_detailed_results(self) -> List[Dict]:
        """Get detailed results for each sample."""
        return self.results
    
    def get_style_based_metrics(self) -> Dict:
        """
        Calculate metrics grouped by handwriting style.
        
        Returns:
            Dictionary with metrics for each style
        """
        style_results = {}
        
        for result in self.results:
            style = result.get('style', 'unknown')
            
            if style not in style_results:
                style_results[style] = {
                    'cers': [],
                    'wers': [],
                    'exact_matches': []
                }
            
            style_results[style]['cers'].append(result['char_level']['cer'])
            style_results[style]['wers'].append(result['word_level']['wer'])
            style_results[style]['exact_matches'].append(result['word_level']['exact_match'])
        
        # Calculate averages for each style
        style_metrics = {}
        for style, metrics in style_results.items():
            style_metrics[style] = {
                'avg_cer': np.mean(metrics['cers']),
                'avg_wer': np.mean(metrics['wers']),
                'exact_match_rate': np.mean(metrics['exact_matches']),
                'num_samples': len(metrics['cers'])
            }
        
        return style_metrics
    
    def print_summary(self) -> None:
        """Print a formatted summary of the evaluation results."""
        summary = self.get_summary()
        
        print("=" * 50)
        print("OCR EVALUATION SUMMARY")
        print("=" * 50)
        print(f"Total Samples: {summary['num_samples']}")
        print("-" * 50)
        print("Character-Level Metrics:")
        print(f"  Character Error Rate (CER): {summary['character_error_rate']:.4f}")
        print(f"  Character Accuracy: {summary['character_accuracy']:.2%}")
        print("-" * 50)
        print("Word-Level Metrics:")
        print(f"  Word Error Rate (WER): {summary['word_error_rate']:.4f}")
        print(f"  Word Accuracy: {summary['word_accuracy']:.2%}")
        print(f"  Exact Match Rate: {summary['exact_match_rate']:.2%}")
        print("-" * 50)
        print("Error Breakdown:")
        errors = summary['total_errors']
        total_errors = sum(errors.values())
        print(f"  Substitutions: {errors['substitutions']}")
        print(f"  Deletions: {errors['deletions']}")
        print(f"  Insertions: {errors['insertions']}")
        print(f"  Total Errors: {total_errors}")
        print("=" * 50)
    
    def plot_accuracy_comparison(self, save_path: Optional[str] = None) -> None:
        """Plot accuracy comparison chart."""
        summary = self.get_summary()
        style_metrics = self.get_style_based_metrics()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Overall accuracy
        metrics = ['Character\nAccuracy', 'Word\nAccuracy', 'Exact Match\nRate']
        values = [
            summary['character_accuracy'],
            summary['word_accuracy'],
            summary['exact_match_rate']
        ]
        
        colors = ['#2ecc71', '#3498db', '#9b59b6']
        bars = axes[0].bar(metrics, values, color=colors)
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Overall OCR Accuracy')
        axes[0].set_ylim(0, 1)
        
        for bar, val in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{val:.1%}', ha='center', va='bottom', fontsize=10)
        
        # Style-based accuracy
        if style_metrics:
            styles = list(style_metrics.keys())
            cer_values = [style_metrics[s]['avg_cer'] for s in styles]
            wer_values = [style_metrics[s]['avg_wer'] for s in styles]
            
            x = np.arange(len(styles))
            width = 0.35
            
            axes[1].bar(x - width/2, cer_values, width, label='CER', color='#e74c3c')
            axes[1].bar(x + width/2, wer_values, width, label='WER', color='#f39c12')
            
            axes[1].set_ylabel('Error Rate')
            axes[1].set_title('Error Rate by Handwriting Style')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(styles, rotation=45, ha='right')
            axes[1].legend()
            axes[1].set_ylim(0, max(max(cer_values), max(wer_values)) * 1.2 if cer_values else 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        
        plt.show()
    
    def plot_error_distribution(self, save_path: Optional[str] = None) -> None:
        """Plot error type distribution."""
        summary = self.get_summary()
        errors = summary['total_errors']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        error_types = list(errors.keys())
        error_counts = list(errors.values())
        colors = ['#e74c3c', '#3498db', '#f39c12']
        
        bars = ax.bar(error_types, error_counts, color=colors)
        ax.set_ylabel('Count')
        ax.set_title('Error Type Distribution')
        
        for bar, count in zip(bars, error_counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   str(count), ha='center', va='bottom', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def reset(self) -> None:
        """Reset all evaluation results."""
        self.results = []


def evaluate_ocr(ocr_results: List[Tuple[str, str]], 
                styles: Optional[List[str]] = None) -> OCREvaluator:
    """
    Convenience function to evaluate OCR results.
    
    Args:
        ocr_results: List of (predicted, ground_truth) tuples
        styles: Optional list of handwriting styles
        
    Returns:
        OCREvaluator with computed metrics
    """
    evaluator = OCREvaluator()
    
    for i, (predicted, ground_truth) in enumerate(ocr_results):
        style = styles[i] if styles and i < len(styles) else None
        evaluator.add_result(predicted, ground_truth, style)
    
    return evaluator


if __name__ == "__main__":
    # Test evaluation
    print("OCR Evaluation Module")
    print("-" * 30)
    
    # Create sample results
    test_cases = [
        ("Hello World", "Hello World"),  # Perfect
        ("Hello Worlc", "Hello World"),  # 1 substitution
        ("Hello", "Hello World"),         # 1 deletion
        ("Hello World Test", "Hello World"),  # 1 insertion
        ("Helo World", "Hello World"),    # 1 substitution
    ]
    
    styles = ['print', 'cursive', 'cursive', 'print', 'messy']
    
    evaluator = evaluate_ocr(test_cases, styles)
    evaluator.print_summary()
    
    # Style-based metrics
    print("\nStyle-based Metrics:")
    style_metrics = evaluator.get_style_based_metrics()
    for style, metrics in style_metrics.items():
        print(f"  {style}: CER={metrics['avg_cer']:.4f}, WER={metrics['avg_wer']:.4f}")

