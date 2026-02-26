"""
Error Analysis module for Handwritten OCR System.
Provides detailed error analysis across different handwriting styles.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter, defaultdict
import pandas as pd
import cv2


class ErrorAnalyzer:
    """Analyzes OCR errors across different handwriting styles."""
    
    def __init__(self):
        """Initialize the error analyzer."""
        self.error_records = []
        self.style_character_errors = defaultdict(lambda: defaultdict(int))
        self.confusion_matrix = defaultdict(lambda: defaultdict(int))
    
    def analyze_errors(self, predicted: str, ground_truth: str, 
                       style: Optional[str] = None) -> Dict:
        """
        Analyze errors between predicted and ground truth text.
        
        Args:
            predicted: Predicted text from OCR
            ground_truth: Ground truth text
            style: Handwriting style
            
        Returns:
            Dictionary containing detailed error analysis
        """
        # Perform character-level alignment
        errors = self._find_errors(predicted, ground_truth)
        
        # Record errors
        error_record = {
            'predicted': predicted,
            'ground_truth': ground_truth,
            'style': style or 'unknown',
            'errors': errors,
            'error_count': errors['total_char_errors']
        }
        
        self.error_records.append(error_record)
        
        # Update style-based error tracking
        if style:
            for error in errors['character_errors']:
                char = error['ground_truth']
                self.style_character_errors[style][char] += 1
        
        # Update confusion matrix
        for error in errors['character_errors']:
            self.confusion_matrix[error['ground_truth']][error['predicted']] += 1
        
        return errors
    
    def _find_errors(self, predicted: str, ground_truth: str) -> Dict:
        """Find all errors using dynamic programming alignment."""
        m, n = len(predicted), len(ground_truth)
        
        # Create DP table for edit distance
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if predicted[i-1] == ground_truth[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        # Backtrack to find alignment and errors
        i, j = m, n
        character_errors = []
        
        while i > 0 or j > 0:
            if i > 0 and j > 0 and predicted[i-1] == ground_truth[j-1]:
                i -= 1
                j -= 1
            elif i > 0 and j > 0:
                character_errors.append({
                    'type': 'substitution',
                    'position': j - 1,
                    'ground_truth': ground_truth[j-1],
                    'predicted': predicted[i-1]
                })
                i -= 1
                j -= 1
            elif i > 0:
                character_errors.append({
                    'type': 'deletion',
                    'position': j,
                    'ground_truth': '',
                    'predicted': predicted[i-1]
                })
                i -= 1
            else:
                character_errors.append({
                    'type': 'insertion',
                    'position': j - 1,
                    'ground_truth': ground_truth[j-1],
                    'predicted': ''
                })
                j -= 1
        
        pred_words = predicted.split()
        gt_words = ground_truth.split()
        word_errors = self._find_word_errors(pred_words, gt_words)
        
        error_types = Counter(e['type'] for e in character_errors)
        
        return {
            'character_errors': character_errors,
            'word_errors': word_errors,
            'error_types': dict(error_types),
            'total_char_errors': len(character_errors),
            'total_word_errors': len(word_errors)
        }
    
    def _find_word_errors(self, pred_words: List[str], gt_words: List[str]) -> List[Dict]:
        """Find word-level errors."""
        errors = []
        
        for i, (p, g) in enumerate(zip(pred_words, gt_words)):
            if p != g:
                errors.append({
                    'position': i,
                    'ground_truth': g,
                    'predicted': p,
                    'error_type': 'substitution'
                })
        
        if len(pred_words) > len(gt_words):
            for i in range(len(gt_words), len(pred_words)):
                errors.append({
                    'position': i,
                    'ground_truth': '',
                    'predicted': pred_words[i],
                    'error_type': 'insertion'
                })
        elif len(gt_words) > len(pred_words):
            for i in range(len(pred_words), len(gt_words)):
                errors.append({
                    'position': i,
                    'ground_truth': gt_words[i],
                    'predicted': '',
                    'error_type': 'deletion'
                })
        
        return errors
    
    def get_error_summary(self) -> Dict:
        """Get summary of all errors."""
        if not self.error_records:
            return {}
        
        total_errors = sum(r['error_count'] for r in self.error_records)
        error_type_counts = Counter()
        
        for record in self.error_records:
            for error_type in record['errors']['error_types']:
                error_type_counts[error_type] += record['errors']['error_types'][error_type]
        
        common_confusions = self._get_common_confusions()
        
        return {
            'total_samples': len(self.error_records),
            'total_errors': total_errors,
            'error_type_counts': dict(error_type_counts),
            'common_confusions': common_confusions,
            'avg_errors_per_sample': total_errors / len(self.error_records)
        }
    
    def _get_common_confusions(self) -> List[Tuple[str, str, int]]:
        """Get most common character confusions."""
        confusions = []
        for gt_char, pred_dict in self.confusion_matrix.items():
            for pred_char, count in pred_dict.items():
                if gt_char != pred_char:
                    confusions.append((gt_char, pred_char, count))
        
        confusions.sort(key=lambda x: x[2], reverse=True)
        return confusions[:10]
    
    def get_style_analysis(self) -> Dict:
        """Analyze errors grouped by handwriting style."""
        style_stats = defaultdict(lambda: {
            'samples': 0,
            'total_errors': 0,
            'error_types': Counter(),
            'character_errors': Counter()
        })
        
        for record in self.error_records:
            style = record['style']
            style_stats[style]['samples'] += 1
            style_stats[style]['total_errors'] += record['error_count']
            
            for error_type, count in record['errors']['error_types'].items():
                style_stats[style]['error_types'][error_type] += count
        
        result = {}
        for style, stats in style_stats.items():
            result[style] = {
                'num_samples': stats['samples'],
                'total_errors': stats['total_errors'],
                'avg_errors': stats['total_errors'] / stats['samples'] if stats['samples'] > 0 else 0,
                'error_types': dict(stats['error_types']),
                'error_rate': stats['total_errors'] / stats['samples'] if stats['samples'] > 0 else 0
            }
        
        return result
    
    def plot_error_distribution(self, save_path: Optional[str] = None) -> None:
        """Plot overall error distribution."""
        summary = self.get_error_summary()
        
        if not summary:
            print("No error data to plot")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        error_types = summary['error_type_counts']
        if error_types:
            axes[0].pie(
                error_types.values(),
                labels=[et.replace('_', ' ').title() for et in error_types.keys()],
                autopct='%1.1f%%',
                colors=['#e74c3c', '#3498db', '#f39c12']
            )
            axes[0].set_title('Error Type Distribution')
        
        common_confusions = summary['common_confusions']
        if common_confusions:
            labels = [f"'{gt}'->'{pred}'" for gt, pred, _ in common_confusions[:8]]
            counts = [count for _, _, count in common_confusions[:8]]
            
            axes[1].barh(labels, counts, color='#9b59b6')
            axes[1].set_xlabel('Count')
            axes[1].set_title('Most Common Character Confusions')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_style_comparison(self, save_path: Optional[str] = None) -> None:
        """Plot error comparison across handwriting styles."""
        style_analysis = self.get_style_analysis()
        
        if not style_analysis:
            print("No style data to plot")
            return
        
        styles = list(style_analysis.keys())
        error_rates = [style_analysis[s]['error_rate'] for s in styles]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(styles, error_rates, color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12'][:len(styles)])
        ax.set_ylabel('Average Errors per Sample')
        ax.set_xlabel('Handwriting Style')
        ax.set_title('OCR Error Rate by Handwriting Style')
        
        for bar, rate in zip(bars, error_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{rate:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def get_difficult_characters(self) -> List[Tuple[str, int]]:
        """Get characters that are most often misrecognized."""
        char_errors = Counter()
        
        for record in self.error_records:
            for error in record['errors']['character_errors']:
                char_errors[error['ground_truth']] += 1
        
        return char_errors.most_common()
    
    def generate_report(self) -> str:
        """Generate a comprehensive error analysis report."""
        summary = self.get_error_summary()
        style_analysis = self.get_style_analysis()
        difficult_chars = self.get_difficult_characters()
        
        report = []
        report.append("=" * 60)
        report.append("HANDWRITTEN OCR ERROR ANALYSIS REPORT")
        report.append("=" * 60)
        
        report.append("\n## Overall Summary")
        report.append(f"Total Samples Analyzed: {summary.get('total_samples', 0)}")
        report.append(f"Total Errors: {summary.get('total_errors', 0)}")
        report.append(f"Average Errors per Sample: {summary.get('avg_errors_per_sample', 0):.2f}")
        
        report.append("\n## Error Types")
        for error_type, count in summary.get('error_type_counts', {}).items():
            report.append(f"  {error_type.title()}: {count}")
        
        report.append("\n## Error Analysis by Handwriting Style")
        for style, stats in style_analysis.items():
            report.append(f"\n  {style}:")
            report.append(f"    Samples: {stats['num_samples']}")
            report.append(f"    Avg Errors: {stats['avg_errors']:.2f}")
            report.append(f"    Error Rate: {stats['error_rate']:.2f}")
        
        if difficult_chars:
            report.append("\n## Most Difficult Characters")
            for char, count in difficult_chars[:10]:
                report.append(f"  '{char}': {count} errors")
        
        common_confusions = summary.get('common_confusions', [])
        if common_confusions:
            report.append("\n## Most Common Character Confusions")
            for gt, pred, count in common_confusions[:5]:
                report.append(f"  '{gt}' -> '{pred}': {count} times")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    def reset(self) -> None:
        """Reset all error analysis data."""
        self.error_records = []
        self.style_character_errors = defaultdict(lambda: defaultdict(int))
        self.confusion_matrix = defaultdict(lambda: defaultdict(int))


def compare_styles(analyzer: ErrorAnalyzer) -> pd.DataFrame:
    """Compare OCR performance across different handwriting styles."""
    style_analysis = analyzer.get_style_analysis()
    
    data = []
    for style, stats in style_analysis.items():
        data.append({
            'Style': style,
            'Samples': stats['num_samples'],
            'Total Errors': stats['total_errors'],
            'Avg Errors': round(stats['avg_errors'], 2),
            'Error Rate': round(stats['error_rate'], 2)
        })
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    print("Error Analysis Module")
    print("-" * 30)
    
    analyzer = ErrorAnalyzer()
    
    test_cases = [
        ("Hello World", "Hello World", "print"),
        ("Helo World", "Hello World", "print"),
        ("Hello", "Hello World", "cursive"),
        ("Helo Worrld", "Hello World", "messy"),
        ("Hello", "Hello World", "neat"),
    ]
    
    for predicted, ground_truth, style in test_cases:
        analyzer.analyze_errors(predicted, ground_truth, style)
    
    print(analyzer.generate_report())
    
    print("\n\nStyle Comparison:")
    print(compare_styles(analyzer))

