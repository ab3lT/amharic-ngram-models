
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

from NGramLanguageModel import AmharicNgramLM
# ============================================================================
# TASK 2: INTRINSIC EVALUATION
# ============================================================================

# class IntrinsicEvaluation:
#     """Intrinsic evaluation using perplexity."""
    
#     def __init__(self, lm: AmharicNgramLM):
#         self.lm = lm
    
#     def calculate_perplexity(self, test_tokens: List[str], n: int, 
#                             smoothing: float = 1e-10) -> float:
#         """Calculate perplexity on test set."""
#         N = len(test_tokens)
#         log_prob_sum = 0.0
        
#         if n == 1:
#             total = sum(self.lm.ngram_counts[1].values())
#             vocab_size = len(self.lm.ngram_counts[1])
            
#             for token in test_tokens:
#                 count = self.lm.ngram_counts[1].get((token,), 0)
#                 prob = (count + smoothing) / (total + smoothing * vocab_size)
#                 log_prob_sum += np.log2(prob)
#         else:
#             for i in range(len(test_tokens) - n + 1):
#                 ngram = tuple(test_tokens[i:i+n])
#                 context = tuple(test_tokens[i:i+n-1])
                
#                 ngram_count = self.lm.ngram_counts[n].get(ngram, 0)
#                 context_count = self.lm.ngram_counts[n-1].get(context, 0)
                
#                 if context_count == 0:
#                     vocab_size = len(self.lm.ngram_counts[1])
#                     total = sum(self.lm.ngram_counts[1].values())
#                     word_count = self.lm.ngram_counts[1].get((test_tokens[i+n-1],), 0)
#                     prob = (word_count + smoothing) / (total + smoothing * vocab_size)
#                 else:
#                     vocab_size = len(self.lm.ngram_counts[1])
#                     prob = (ngram_count + smoothing) / (context_count + smoothing * vocab_size)
                
#                 log_prob_sum += np.log2(prob)
        
#         perplexity = 2 ** (-log_prob_sum / N)
#         return perplexity
    
#     def evaluate(self, test_data: List[str]):
#         """Perform intrinsic evaluation."""
#         print("\n=== TASK 2: INTRINSIC EVALUATION (Perplexity) ===")
        
#         # Prepare test tokens
#         test_tokens = []
#         for text in test_data:
#             test_tokens.extend(self.lm.preprocess(str(text)))
        
#         print(f"Test set size: {len(test_tokens)} tokens")
        
#         results = {}
#         for n in [1, 2, 3, 4]:
#             perplexity = self.calculate_perplexity(test_tokens, n)
#             results[n] = perplexity
#             print(f"\n{n}-gram Model Perplexity: {perplexity:.2f}")
        
#         # Visualize
#         plt.figure(figsize=(10, 6))
#         plt.bar(results.keys(), results.values(), color='skyblue', edgecolor='navy')
#         plt.xlabel('N-gram Order', fontsize=12)
#         plt.ylabel('Perplexity', fontsize=12)
#         plt.title('Perplexity Comparison Across N-gram Models', fontsize=14, fontweight='bold')
#         plt.xticks([1, 2, 3, 4])
#         plt.grid(axis='y', alpha=0.3)
        
#         for n, perp in results.items():
#             plt.text(n, perp, f'{perp:.1f}', ha='center', va='bottom')
        
#         plt.tight_layout()
#         plt.savefig('perplexity_comparison.png', dpi=300, bbox_inches='tight')
#         print("\nPerplexity plot saved as 'perplexity_comparison.png'")
#         plt.show()
        
#         print("\n--- Analysis ---")
#         print("Lower perplexity = better model")
#         print("Perplexity measures how well the model predicts the test data")
class IntrinsicEvaluation:
    """Intrinsic evaluation using perplexity and other metrics."""
    
    def __init__(self, lm: AmharicNgramLM):
        self.lm = lm
    
    def calculate_perplexity(self, test_tokens: List[str], n: int, 
                            smoothing: float = 1e-10) -> float:
        """Calculate perplexity on test set."""
        N = len(test_tokens)
        if N == 0:
            return float('inf')
        
        log_prob_sum = 0.0
        
        if n == 1:
            total = sum(self.lm.ngram_counts[1].values())
            vocab_size = len(self.lm.ngram_counts[1])
            
            for token in test_tokens:
                count = self.lm.ngram_counts[1].get((token,), 0)
                prob = (count + smoothing) / (total + smoothing * vocab_size)
                if prob > 0:
                    log_prob_sum += np.log2(prob)
        else:
            vocab_size = len(self.lm.ngram_counts[1])
            
            for i in range(len(test_tokens) - n + 1):
                ngram = tuple(test_tokens[i:i+n])
                context = tuple(test_tokens[i:i+n-1])
                
                ngram_count = self.lm.ngram_counts[n].get(ngram, 0)
                context_count = self.lm.ngram_counts[n-1].get(context, 0)
                
                if context_count == 0:
                    # Backoff to unigram
                    total = sum(self.lm.ngram_counts[1].values())
                    word_count = self.lm.ngram_counts[1].get((test_tokens[i+n-1],), 0)
                    prob = (word_count + smoothing) / (total + smoothing * vocab_size)
                else:
                    prob = (ngram_count + smoothing) / (context_count + smoothing * vocab_size)
                
                if prob > 0:
                    log_prob_sum += np.log2(prob)
        
        avg_log_prob = log_prob_sum / N
        perplexity = 2 ** (-avg_log_prob)
        return perplexity
    
    def evaluate(self, test_tokens: List[str]):
        """Perform intrinsic evaluation."""
        print("\n" + "="*70)
        print("TASK 2: INTRINSIC EVALUATION")
        print("="*70)
        
        print(f"\nTest set size: {len(test_tokens):,} tokens")
        print(f"Test vocabulary size: {len(set(test_tokens)):,} unique tokens")
        
        results = {}
        print(f"\n{'='*60}")
        print("PERPLEXITY SCORES")
        print(f"{'='*60}")
        print(f"\n{'Model':<15} {'Perplexity':<15} {'Interpretation':<30}")
        print("-" * 60)
        
        for n in [1, 2, 3, 4]:
            perplexity = self.calculate_perplexity(test_tokens, n)
            results[n] = perplexity
            
            # Interpretation
            if perplexity < 100:
                interp = "Excellent"
            elif perplexity < 300:
                interp = "Good"
            elif perplexity < 500:
                interp = "Fair"
            else:
                interp = "Poor"
            
            print(f"{n}-gram{'':<9} {perplexity:<15.2f} {interp:<30}")
        
        # Additional metrics
        print(f"\n{'='*60}")
        print("ADDITIONAL METRICS")
        print(f"{'='*60}")
        
        # Coverage
        test_vocab = set(test_tokens)
        train_vocab = set([t[0] for t in self.lm.ngram_counts[1].keys()])
        oov_rate = len(test_vocab - train_vocab) / len(test_vocab)
        
        print(f"\nOut-of-Vocabulary (OOV) Rate: {oov_rate:.4f} ({oov_rate*100:.2f}%)")
        print(f"Coverage: {(1-oov_rate)*100:.2f}%")
        
        # Visualize perplexity
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        bars = ax1.bar(results.keys(), results.values(), color=colors, 
                       edgecolor='black', linewidth=1.5)
        ax1.set_xlabel('N-gram Order', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Perplexity', fontsize=13, fontweight='bold')
        ax1.set_title('Perplexity Comparison Across N-gram Models', 
                     fontsize=14, fontweight='bold')
        ax1.set_xticks([1, 2, 3, 4])
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, (n, perp) in zip(bars, results.items()):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{perp:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Line plot
        ax2.plot(list(results.keys()), list(results.values()), 
                marker='o', markersize=10, linewidth=2.5, color='#E74C3C')
        ax2.set_xlabel('N-gram Order', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Perplexity', fontsize=13, fontweight='bold')
        ax2.set_title('Perplexity Trend', fontsize=14, fontweight='bold')
        ax2.set_xticks([1, 2, 3, 4])
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        for n, perp in results.items():
            ax2.annotate(f'{perp:.1f}', xy=(n, perp), xytext=(5, 5),
                        textcoords='offset points', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('perplexity_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✓ Perplexity plots saved as 'perplexity_comparison.png'")
        plt.show()
        
        print("\n" + "="*60)
        print("INTERPRETATION")
        print("="*60)
        print("""
        Perplexity measures how well the model predicts the test data.
        - Lower perplexity = Better model
        - Perplexity can be interpreted as the average branching factor
        - A perplexity of X means the model is as confused as if it had 
          to choose uniformly among X possibilities
        
        Typical ranges:
        - < 100: Excellent performance
        - 100-300: Good performance
        - 300-500: Fair performance
        - > 500: Poor performance (needs improvement)
        """)
        
        return results