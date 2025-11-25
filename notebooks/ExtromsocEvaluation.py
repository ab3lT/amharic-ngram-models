# ============================================================================
# TASK 3: EXTRINSIC EVALUATION
# ============================================================================

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, context_tuple
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, classification_report

from NGramLanguageModel import AmharicNgramLM

# class ExtrinsicEvaluation:
    # """Extrinsic evaluation using text classification task."""
    
    # def __init__(self, lm: AmharicNgramLM):
    #     self.lm = lm
    
    # def extract_ngram_features(self, text: str, n: int, top_k: int = 100) -> Dict:
    #     """Extract n-gram features from text."""
    #     tokens = self.lm.preprocess(text)
    #     ngrams = self.lm.generate_ngrams(n, tokens)
    #     ngram_counts = Counter(ngrams)
        
    #     # Get top k n-grams from training
    #     top_ngrams = [ng for ng, _ in self.lm.ngram_counts[n].most_common(top_k)]
        
    #     # Create feature vector
    #     features = {}
    #     for ngram in top_ngrams:
    #         features[' '.join(ngram)] = ngram_counts.get(ngram, 0)
        
    #     return features
    
    # def evaluate_classification(self, labeled_data: List[Tuple[str, str]]):
    #     """
    #     Evaluate using a simple classification task.
    #     labeled_data: List of (text, label) tuples
    #     """
    #     print("\n=== TASK 3: EXTRINSIC EVALUATION (Text Classification) ===")
    #     print("\nUsing n-gram features for classification task")
        

        
    #     # If you have labeled data, use it. Otherwise, create synthetic task
    #     print("\nNote: For actual evaluation, provide labeled data")
    #     print("Example task: Document categorization, sentiment analysis, etc.")
        
    #     results = {}
        
    #     for n in [1, 2, 3]:
    #         print(f"\n--- Evaluating {n}-gram features ---")
            
    #         # Extract features
    #         X = [self.extract_ngram_features(text, n) for text, _ in labeled_data]
    #         y = [label for _, label in labeled_data]
            
    #         # Vectorize
    #         vectorizer = DictVectorizer(sparse=True)
    #         X_vec = vectorizer.fit_transform(X)
            
    #         # Split data
    #         X_train, X_test, y_train, y_test = train_test_split(
    #             X_vec, y, test_size=0.2, random_state=42
    #         )
            
    #         # Train classifier
    #         clf = MultinomialNB()
    #         clf.fit(X_train, y_train)
            
    #         # Predict
    #         y_pred = clf.predict(X_test)
            
    #         # Evaluate
    #         accuracy = accuracy_score(y_test, y_pred)
    #         results[n] = accuracy
            
    #         print(f"Accuracy: {accuracy:.4f}")
    #         print(f"\nClassification Report:")
    #         print(classification_report(y_test, y_pred))
        
    #     # Visualize results
    #     plt.figure(figsize=(10, 6))
    #     plt.bar(results.keys(), results.values(), color='coral', edgecolor='darkred')
    #     plt.xlabel('N-gram Order', fontsize=12)
    #     plt.ylabel('Classification Accuracy', fontsize=12)
    #     plt.title('Classification Performance Using N-gram Features', 
    #              fontsize=14, fontweight='bold')
    #     plt.ylim([0, 1])
    #     plt.xticks([1, 2, 3])
    #     plt.grid(axis='y', alpha=0.3)
        
    #     for n, acc in results.items():
    #         plt.text(n, acc, f'{acc:.3f}', ha='center', va='bottom')
        
    #     plt.tight_layout()
    #     plt.savefig('classification_accuracy.png', dpi=300, bbox_inches='tight')
    #     print("\nAccuracy plot saved as 'classification_accuracy.png'")
    #     plt.show()
    
class ExtrinsicEvaluation:
    """Extrinsic evaluation using text completion task."""
    
    def __init__(self, lm: AmharicNgramLM):
        self.lm = lm
    
    def prepare_completion_task(self, test_tokens: List[str], 
                               context_size: int = 3) -> List[Tuple]:
        """Prepare text completion evaluation task."""
        tasks = []
        
        for i in range(context_size, len(test_tokens)):
            context = test_tokens[i-context_size:i]
            target = test_tokens[i]
            tasks.append((context, target))
        
        return tasks
    
    def predict_next_word(self, context: List[str], n: int, top_k: int = 5) -> List[Tuple[str, float]]:
        """Predict next word given context."""
        if n == 1:
            # Unigram: just return most common words
            predictions = self.lm.ngram_counts[1].most_common(top_k)
            return [(word[0], self.lm.ngram_probs[1][word]) for word, count in predictions]
        
        # Use last n-1 words as context
        # Find all n-grams with this context
        candidates = {}
        for ngram, count in self.lm.ngram_counts[n].items():
            if ngram[:-1] == context_tuple:
                candidates[ngram[-1]] = count

        if not candidates:
            # Backoff to unigram
            predictions = self.lm.ngram_counts[1].most_common(top_k)
            return [(word[0], self.lm.ngram_probs[1][word]) for word, count in predictions]

        # Calculate probabilities
        total = sum(candidates.values())
        predictions = sorted([(word, count/total) for word, count in candidates.items()],
                           key=lambda x: x[1], reverse=True)

        return predictions[:top_k]

    def evaluate_completion(self, test_tokens: List[str], sample_size: int = 1000):
        """Evaluate using text completion task."""
        print("\n" + "="*70)
        print("TASK 3: EXTRINSIC EVALUATION - TEXT COMPLETION")
        print("="*70)

        print("\nTask Description:")
        print("Given a context of previous words, predict the next word.")
        print("Evaluation metrics: Accuracy @ K (K = 1, 3, 5)")

        # Prepare tasks
        tasks = self.prepare_completion_task(test_tokens)

        # Sample for efficiency
        if len(tasks) > sample_size:
            tasks = random.sample(tasks, sample_size)

        print(f"\nEvaluating on {len(tasks):,} prediction tasks...")

        results = {}

        for n in [1, 2, 3, 4]:
            print(f"\n{'='*50}")
            print(f"Evaluating {n}-gram model...")
            print(f"{'='*50}")

            correct_at_1 = 0
            correct_at_3 = 0
            correct_at_5 = 0

            for context, target in tasks:
                predictions = self.predict_next_word(context, n, top_k=5)

                if predictions:
                    predicted_words = [word for word, _ in predictions]

                    if target in predicted_words[:1]:
                        correct_at_1 += 1
                        correct_at_3 += 1
                        correct_at_5 += 1
                    elif target in predicted_words[:3]:
                        correct_at_3 += 1
                        correct_at_5 += 1
                    elif target in predicted_words[:5]:
                        correct_at_5 += 1

            acc_at_1 = correct_at_1 / len(tasks)
            acc_at_3 = correct_at_3 / len(tasks)
            acc_at_5 = correct_at_5 / len(tasks)

            results[n] = {
                'acc@1': acc_at_1,
                'acc@3': acc_at_3,
                'acc@5': acc_at_5
            }

            print(f"Accuracy @ 1: {acc_at_1:.4f} ({acc_at_1*100:.2f}%)")
            print(f"Accuracy @ 3: {acc_at_3:.4f} ({acc_at_3*100:.2f}%)")
            print(f"Accuracy @ 5: {acc_at_5:.4f} ({acc_at_5*100:.2f}%)")

        # Visualize results
        self.visualize_results(results)

        # Show examples
        self.show_prediction_examples(test_tokens, n=3, num_examples=5)

        return results

    def visualize_results(self, results: Dict):
        """Visualize extrinsic evaluation results."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Grouped bar chart
        n_values = list(results.keys())
        acc_1 = [results[n]['acc@1'] for n in n_values]
        acc_3 = [results[n]['acc@3'] for n in n_values]
        acc_5 = [results[n]['acc@5'] for n in n_values]

        x = np.arange(len(n_values))
        width = 0.25

        bars1 = ax1.bar(x - width, acc_1, width, label='Top-1 Accuracy', 
                       color='#FF6B6B', edgecolor='black')
        bars2 = ax1.bar(x, acc_3, width, label='Top-3 Accuracy', 
                       color='#4ECDC4', edgecolor='black')
        bars3 = ax1.bar(x + width, acc_5, width, label='Top-5 Accuracy', 
                       color='#45B7D1', edgecolor='black')

        ax1.set_xlabel('N-gram Order', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
        ax1.set_title('Text Completion Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'{n}-gram' for n in n_values])
        ax1.legend(fontsize=11)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_ylim([0, 1])

        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)

        # Line plot
        for metric, label, color in [('acc@1', 'Top-1', '#FF6B6B'),
                                     ('acc@3', 'Top-3', '#4ECDC4'),
                                     ('acc@5', 'Top-5', '#45B7D1')]:
            values = [results[n][metric] for n in n_values]
            ax2.plot(n_values, values, marker='o', markersize=10, 
                    linewidth=2.5, label=label, color=color)

        ax2.set_xlabel('N-gram Order', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
        ax2.set_title('Accuracy Trends', fontsize=14, fontweight='bold')
        ax2.set_xticks(n_values)
        ax2.set_xticklabels([f'{n}-gram' for n in n_values])
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_ylim([0, 1])

        plt.tight_layout()
        plt.savefig('extrinsic_evaluation.png', dpi=300, bbox_inches='tight')
        print("\n✓ Extrinsic evaluation plots saved as 'extrinsic_evaluation.png'")
        plt.show()

    def show_prediction_examples(self, test_tokens: List[str], n: int = 3, 
                                 num_examples: int = 5):
        """Show example predictions."""
        print(f"\n{'='*70}")
        print(f"EXAMPLE PREDICTIONS ({n}-gram model)")
        print(f"{'='*70}")

        tasks = self.prepare_completion_task(test_tokens)
        sample_tasks = random.sample(tasks, min(num_examples, len(tasks)))

        for i, (context, target) in enumerate(sample_tasks, 1):
            print(f"\nExample {i}:")
            print(f"  Context: {' '.join(context)}")
            print(f"  Actual next word: {target}")
            print(f"  Top 5 predictions:")

            predictions = self.predict_next_word(context, n, top_k=5)
            for rank, (word, prob) in enumerate(predictions, 1):
                marker = "✓" if word == target else " "
                print(f"{marker} {rank}. {word} (prob: {prob:.4f})")