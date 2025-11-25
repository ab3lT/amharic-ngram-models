import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import re
from itertools import islice
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns
from typing import List, Tuple, Dict
import random

# ============================================================================
# TASK 1: N-GRAM LANGUAGE MODEL
# ============================================================================

# class AmharicNgramLM:
#     def __init__(self, text_data: List[str]):
#         """Initialize with text data."""
#         self.text_data = text_data
#         self.tokens = []
#         self.ngrams = {}
#         self.ngram_counts = {}
#         self.ngram_probs = {}
        
#         # Amharic stop words (common ones)
#         self.stopwords = {
#             'እና', 'ወደ', 'ከ', 'በ', 'ለ', 'ነው', 'ናቸው', 'ነበር', 
#             'ላይ', 'ውስጥ', 'ስለ', 'ይህ', 'ያ', 'እነዚህ', 'እነዚያ',
#             'አንድ', 'ሁለት', 'ስለዚህ', 'ግን', 'ነገር', 'አለ', 'የለም'
#         }
    
#     def preprocess(self, text: str) -> List[str]:
#         """Preprocess Amharic text."""
#         # Remove extra whitespace
#         text = re.sub(r'\s+', ' ', text)
#         # Tokenize by whitespace
#         tokens = text.strip().split()
#         # Remove punctuation (keeping Amharic characters)
#         tokens = [re.sub(r'[^\u1200-\u137F]+', '', token) for token in tokens]
#         # Remove empty tokens
#         tokens = [t for t in tokens if t]
#         return tokens
    
#     def tokenize_corpus(self):
#         """Tokenize entire corpus."""
#         print("Tokenizing corpus...")
#         for text in self.text_data:
#             self.tokens.extend(self.preprocess(str(text)))
#         print(f"Total tokens: {len(self.tokens)}")
    
#     def generate_ngrams(self, n: int, tokens: List[str] = None) -> List[Tuple]:
#         """Generate n-grams from tokens."""
#         if tokens is None:
#             tokens = self.tokens
        
#         ngrams = []
#         for i in range(len(tokens) - n + 1):
#             ngrams.append(tuple(tokens[i:i+n]))
#         return ngrams
    
#     def create_all_ngrams(self):
#         """Create n-grams for n=1,2,3,4."""
#         print("\n=== 1.1 Creating N-grams ===")
#         for n in range(1, 5):
#             self.ngrams[n] = self.generate_ngrams(n)
#             self.ngram_counts[n] = Counter(self.ngrams[n])
#             print(f"\n{n}-grams (sample of first 10):")
#             for ngram in list(self.ngrams[n])[:10]:
#                 print(f"  {' '.join(ngram)}")
#             print(f"Total {n}-grams: {len(self.ngrams[n])}")
#             print(f"Unique {n}-grams: {len(self.ngram_counts[n])}")
    
#     def calculate_probabilities(self):
#         """Calculate probabilities for all n-grams."""
#         print("\n=== 1.2 Calculating N-gram Probabilities ===")
#         for n in range(1, 5):
#             total = sum(self.ngram_counts[n].values())
#             self.ngram_probs[n] = {
#                 ngram: count / total 
#                 for ngram, count in self.ngram_counts[n].items()
#             }
            
#             # Get top 10
#             top_10 = self.ngram_counts[n].most_common(10)
#             print(f"\nTop 10 most likely {n}-grams:")
#             for i, (ngram, count) in enumerate(top_10, 1):
#                 prob = self.ngram_probs[n][ngram]
#                 print(f"  {i}. {' '.join(ngram)}: count={count}, prob={prob:.6f}")
    
#     def calculate_conditional_probability(self, word: str, prev_word: str) -> float:
#         """Calculate P(word | prev_word) using bigrams."""
#         bigram = (prev_word, word)
#         bigram_count = self.ngram_counts[2].get(bigram, 0)
#         prev_word_count = self.ngram_counts[1].get((prev_word,), 0)
        
#         if prev_word_count == 0:
#             return 0.0
#         return bigram_count / prev_word_count
    
#     def show_conditional_probabilities(self):
#         """Show examples of conditional probabilities."""
#         print("\n=== 1.3 Conditional Probabilities P(word|prev_word) ===")
        
#         # Get some common bigrams
#         common_bigrams = self.ngram_counts[2].most_common(20)
        
#         print("\nSample conditional probabilities:")
#         for bigram, _ in common_bigrams[:10]:
#             prev_word, word = bigram
#             cond_prob = self.calculate_conditional_probability(word, prev_word)
#             print(f"  P('{word}' | '{prev_word}') = {cond_prob:.4f}")
    
#     def remove_stopwords(self, tokens: List[str]) -> List[str]:
#         """Remove stop words from tokens."""
#         return [t for t in tokens if t not in self.stopwords]
    
#     def recompute_without_stopwords(self):
#         """Recompute n-grams after removing stopwords."""
#         print("\n=== 1.4 N-grams After Stop Word Removal ===")
        
#         tokens_no_stop = self.remove_stopwords(self.tokens)
#         print(f"Tokens after stopword removal: {len(tokens_no_stop)}")
        
#         self.ngrams_no_stop = {}
#         self.ngram_counts_no_stop = {}
        
#         for n in range(1, 5):
#             self.ngrams_no_stop[n] = self.generate_ngrams(n, tokens_no_stop)
#             self.ngram_counts_no_stop[n] = Counter(self.ngrams_no_stop[n])
            
#             top_10 = self.ngram_counts_no_stop[n].most_common(10)
#             print(f"\nTop 10 {n}-grams (without stopwords):")
#             for i, (ngram, count) in enumerate(top_10, 1):
#                 print(f"  {i}. {' '.join(ngram)}: count={count}")
    
#     def create_wordclouds(self):
#         """Create word clouds for unigrams, bigrams, trigrams."""
#         print("\n=== 1.5 Generating Word Clouds ===")
        
#         fig, axes = plt.subplots(3, 2, figsize=(15, 18))
#         fig.suptitle('Word Clouds: Before and After Stopword Removal', 
#                      fontsize=16, fontweight='bold')
        
#         titles = [
#             ('Unigrams (with stopwords)', 'Unigrams (no stopwords)'),
#             ('Bigrams (with stopwords)', 'Bigrams (no stopwords)'),
#             ('Trigrams (with stopwords)', 'Trigrams (no stopwords)')
#         ]
        
#         for idx, n in enumerate([1, 2, 3]):
#             # With stopwords
#             ngram_freq = {
#                 ' '.join(ngram): count 
#                 for ngram, count in self.ngram_counts[n].most_common(100)
#             }
#             wc = WordCloud(width=800, height=400, background_color='white',
#                           font_path=None).generate_from_frequencies(ngram_freq)
#             axes[idx, 0].imshow(wc, interpolation='bilinear')
#             axes[idx, 0].set_title(titles[idx][0], fontsize=12)
#             axes[idx, 0].axis('off')
            
#             # Without stopwords
#             ngram_freq_no_stop = {
#                 ' '.join(ngram): count 
#                 for ngram, count in self.ngram_counts_no_stop[n].most_common(100)
#             }
#             wc_no_stop = WordCloud(width=800, height=400, background_color='white',
#                                   font_path=None).generate_from_frequencies(ngram_freq_no_stop)
#             axes[idx, 1].imshow(wc_no_stop, interpolation='bilinear')
#             axes[idx, 1].set_title(titles[idx][1], fontsize=12)
#             axes[idx, 1].axis('off')
        
#         plt.tight_layout()
#         plt.savefig('wordclouds_amharic.png', dpi=300, bbox_inches='tight')
#         print("Word clouds saved as 'wordclouds_amharic.png'")
#         plt.show()
    
#     def calculate_sentence_probability(self, sentence: str, n: int = 2, 
#                                        smoothing: float = 1e-10) -> float:
#         """Calculate probability of a sentence using n-gram model."""
#         tokens = self.preprocess(sentence)
        
#         if len(tokens) == 0:
#             return 0.0
        
#         if n == 1:
#             # Unigram model
#             prob = 1.0
#             total_unigrams = sum(self.ngram_counts[1].values())
#             for token in tokens:
#                 count = self.ngram_counts[1].get((token,), 0)
#                 prob *= (count + smoothing) / (total_unigrams + smoothing * len(self.ngram_counts[1]))
#             return prob
        
#         else:
#             # N-gram model with backoff
#             prob = 1.0
#             for i in range(len(tokens) - n + 1):
#                 ngram = tuple(tokens[i:i+n])
#                 context = tuple(tokens[i:i+n-1])
                
#                 ngram_count = self.ngram_counts[n].get(ngram, 0)
#                 context_count = self.ngram_counts[n-1].get(context, 0)
                
#                 if context_count == 0:
#                     # Backoff to unigram
#                     vocab_size = len(self.ngram_counts[1])
#                     total = sum(self.ngram_counts[1].values())
#                     word_count = self.ngram_counts[1].get((tokens[i+n-1],), 0)
#                     prob *= (word_count + smoothing) / (total + smoothing * vocab_size)
#                 else:
#                     prob *= (ngram_count + smoothing) / (context_count + smoothing * len(self.ngram_counts[1]))
            
#             return prob
    
#     def evaluate_sentences(self):
#         """Evaluate probability of given sentences."""
#         print("\n=== 1.6 Sentence Probability Evaluation ===")
        
#         test_sentences = [
#             "ኢትዮጵያ ታሪካዊ ሀገር ናት",
#             # Add more test sentences as needed
#         ]
        
#         for sentence in test_sentences:
#             print(f"\nSentence: {sentence}")
#             for n in [1, 2, 3, 4]:
#                 prob = self.calculate_sentence_probability(sentence, n)
#                 log_prob = np.log10(prob) if prob > 0 else float('-inf')
#                 print(f"  {n}-gram probability: {prob:.2e} (log10: {log_prob:.4f})")
    
#     def generate_random_sentence(self, n: int, length: int = 10, 
#                                 start_token: str = None) -> str:
#         """Generate random sentence using n-gram model."""
#         if n == 1:
#             # Unigram generation
#             words = [word[0] for word in self.ngram_counts[1].keys()]
#             probs = [self.ngram_probs[1][word] for word in self.ngram_counts[1].keys()]
#             generated = np.random.choice(words, size=length, p=probs)
#             return ' '.join(generated)
        
#         else:
#             # N-gram generation
#             if start_token is None:
#                 # Random start
#                 start_ngram = random.choice(list(self.ngram_counts[n].keys()))
#                 generated = list(start_ngram)
#             else:
#                 generated = self.preprocess(start_token)
#                 if len(generated) < n - 1:
#                     # Pad with random words
#                     words = [word[0] for word in self.ngram_counts[1].keys()]
#                     generated = words[:n-1]
            
#             for _ in range(length - len(generated)):
#                 context = tuple(generated[-(n-1):])
                
#                 # Find all n-grams starting with context
#                 candidates = []
#                 for ngram, count in self.ngram_counts[n].items():
#                     if ngram[:-1] == context:
#                         candidates.append((ngram[-1], count))
                
#                 if not candidates:
#                     # Backoff: choose random word
#                     next_word = random.choice([word[0] for word in self.ngram_counts[1].keys()])
#                 else:
#                     words, counts = zip(*candidates)
#                     probs = np.array(counts) / sum(counts)
#                     next_word = np.random.choice(words, p=probs)
                
#                 generated.append(next_word)
            
#             return ' '.join(generated)
    
#     def demonstrate_generation(self):
#         """Generate random sentences with different n values."""
#         print("\n=== 1.7 Random Sentence Generation ===")
#         print("\nObservation: As n increases, sentences become more coherent")
#         print("but less diverse. Higher n captures more context.\n")
        
#         for n in [1, 2, 3, 4]:
#             print(f"\n{n}-gram generated sentences:")
#             for i in range(3):
#                 sentence = self.generate_random_sentence(n, length=10)
#                 print(f"  {i+1}. {sentence}")
class AmharicNgramLM:
    def __init__(self, corpus_text: str):
        """Initialize with corpus text."""
        self.corpus_text = corpus_text
        self.tokens = []
        self.ngrams = {}
        self.ngram_counts = {}
        self.ngram_probs = {}
        
        # Amharic stop words (expanded list)
        self.stopwords = {
            'እና', 'ወደ', 'ከ', 'በ', 'ለ', 'ነው', 'ናቅው', 'ነበር', 
            'ላይ', 'ውስጥ', 'ስለ', 'ይህ', 'ያ', 'እነዚህ', 'እነዚያ',
            'አንድ', 'ሁለት', 'ስለዚህ', 'ግን', 'ነገር', 'አለ', 'የለም',
            'ናት', 'ናቸው', 'የሚ', 'እንደ', 'ወይም', 'ስለ', 'በተ',
            'እንዲ', 'አል', 'መ', 'ስ', 'ን', 'ም'
        }
        
        # Statistics storage
        self.stats = {}
    
    def preprocess(self, text: str) -> List[str]:
        """Preprocess Amharic text."""
        # Split by sentences first (optional)
        text = re.sub(r'[።!?;]+', ' . ', text)  # Replace Amharic/English punctuation
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Tokenize by whitespace
        tokens = text.strip().split()
        
        # Clean tokens - keep only Amharic characters and punctuation markers
        cleaned_tokens = []
        for token in tokens:
            # Keep sentence markers
            if token == '.':
                cleaned_tokens.append(token)
            else:
                # Remove non-Amharic characters but keep the word
                cleaned = re.sub(r'[^\u1200-\u137F]+', '', token)
                if cleaned:
                    cleaned_tokens.append(cleaned)
        
        return cleaned_tokens
    
    def tokenize_corpus(self):
        """Tokenize entire corpus."""
        print("\n" + "="*70)
        print("TOKENIZING CORPUS")
        print("="*70)
        self.tokens = self.preprocess(self.corpus_text)
        print(f"Total tokens: {len(self.tokens):,}")
        print(f"Sample tokens: {self.tokens[:20]}")
        
        # Calculate vocabulary statistics
        vocab = set(self.tokens)
        print(f"Vocabulary size: {len(vocab):,} unique tokens")
        self.stats['total_tokens'] = len(self.tokens)
        self.stats['vocab_size'] = len(vocab)
    
    def generate_ngrams(self, n: int, tokens: List[str] = None) -> List[Tuple]:
        """Generate n-grams from tokens."""
        if tokens is None:
            tokens = self.tokens
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngrams.append(tuple(tokens[i:i+n]))
        return ngrams
    
    def create_all_ngrams(self):
        """Create n-grams for n=1,2,3,4."""
        print("\n" + "="*70)
        print("TASK 1.1: CREATING N-GRAMS")
        print("="*70)
        
        for n in range(1, 5):
            print(f"\n{'='*50}")
            print(f"Creating {n}-grams...")
            print(f"{'='*50}")
            
            self.ngrams[n] = self.generate_ngrams(n)
            self.ngram_counts[n] = Counter(self.ngrams[n])
            
            print(f"\nTotal {n}-grams: {len(self.ngrams[n]):,}")
            print(f"Unique {n}-grams: {len(self.ngram_counts[n]):,}")
            
            print(f"\nSample {n}-grams (first 15):")
            for i, ngram in enumerate(list(self.ngrams[n])[:15], 1):
                print(f"  {i:2d}. {' '.join(ngram)}")
            
            # Store stats
            self.stats[f'{n}gram_total'] = len(self.ngrams[n])
            self.stats[f'{n}gram_unique'] = len(self.ngram_counts[n])
    
    def calculate_probabilities(self):
        """Calculate probabilities for all n-grams."""
        print("\n" + "="*70)
        print("TASK 1.2: CALCULATING N-GRAM PROBABILITIES")
        print("="*70)
        
        for n in range(1, 5):
            print(f"\n{'='*50}")
            print(f"{n}-GRAM PROBABILITIES")
            print(f"{'='*50}")
            
            total = sum(self.ngram_counts[n].values())
            self.ngram_probs[n] = {
                ngram: count / total 
                for ngram, count in self.ngram_counts[n].items()
            }
            
            # Get top 10
            top_10 = self.ngram_counts[n].most_common(10)
            print(f"\nTop 10 Most Likely {n}-grams:")
            print(f"{'Rank':<6} {'N-gram':<40} {'Count':<10} {'Probability':<12}")
            print("-" * 70)
            
            for i, (ngram, count) in enumerate(top_10, 1):
                prob = self.ngram_probs[n][ngram]
                ngram_str = ' '.join(ngram)
                print(f"{i:<6} {ngram_str:<40} {count:<10} {prob:.8f}")
    
    def calculate_conditional_probability(self, word: str, prev_word: str) -> float:
        """Calculate P(word | prev_word) using bigrams."""
        bigram = (prev_word, word)
        bigram_count = self.ngram_counts[2].get(bigram, 0)
        prev_word_count = self.ngram_counts[1].get((prev_word,), 0)
        
        if prev_word_count == 0:
            return 0.0
        return bigram_count / prev_word_count
    
    def show_conditional_probabilities(self):
        """Show examples of conditional probabilities."""
        print("\n" + "="*70)
        print("TASK 1.3: CONDITIONAL PROBABILITIES P(word|prev_word)")
        print("="*70)
        
        # Get some common bigrams
        common_bigrams = self.ngram_counts[2].most_common(30)
        
        print("\nTop 20 Conditional Probabilities:")
        print(f"{'Rank':<6} {'Bigram (prev_word, word)':<45} {'P(word|prev_word)':<15}")
        print("-" * 70)
        
        displayed = 0
        for bigram, _ in common_bigrams:
            if displayed >= 20:
                break
            prev_word, word = bigram
            cond_prob = self.calculate_conditional_probability(word, prev_word)
            bigram_str = f"P('{word}' | '{prev_word}')"
            print(f"{displayed+1:<6} {bigram_str:<45} {cond_prob:.6f}")
            displayed += 1
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stop words from tokens."""
        return [t for t in tokens if t not in self.stopwords]
    
    def recompute_without_stopwords(self):
        """Recompute n-grams after removing stopwords."""
        print("\n" + "="*70)
        print("TASK 1.4: N-GRAMS AFTER STOPWORD REMOVAL")
        print("="*70)
        
        tokens_no_stop = self.remove_stopwords(self.tokens)
        print(f"\nTokens before stopword removal: {len(self.tokens):,}")
        print(f"Tokens after stopword removal: {len(tokens_no_stop):,}")
        print(f"Tokens removed: {len(self.tokens) - len(tokens_no_stop):,} ({100*(len(self.tokens) - len(tokens_no_stop))/len(self.tokens):.2f}%)")
        
        self.ngrams_no_stop = {}
        self.ngram_counts_no_stop = {}
        
        for n in range(1, 5):
            print(f"\n{'='*50}")
            print(f"{n}-GRAMS (WITHOUT STOPWORDS)")
            print(f"{'='*50}")
            
            self.ngrams_no_stop[n] = self.generate_ngrams(n, tokens_no_stop)
            self.ngram_counts_no_stop[n] = Counter(self.ngrams_no_stop[n])
            
            print(f"Total {n}-grams: {len(self.ngrams_no_stop[n]):,}")
            print(f"Unique {n}-grams: {len(self.ngram_counts_no_stop[n]):,}")
            
            top_10 = self.ngram_counts_no_stop[n].most_common(10)
            print(f"\nTop 10 {n}-grams (without stopwords):")
            print(f"{'Rank':<6} {'N-gram':<40} {'Count':<10}")
            print("-" * 60)
            
            for i, (ngram, count) in enumerate(top_10, 1):
                ngram_str = ' '.join(ngram)
                print(f"{i:<6} {ngram_str:<40} {count:<10}")
    
    def create_wordclouds(self):
        """Create word clouds for unigrams, bigrams, trigrams."""
        print("\n" + "="*70)
        print("TASK 1.5: GENERATING WORD CLOUDS")
        print("="*70)
        
        fig, axes = plt.subplots(3, 2, figsize=(16, 20))
        fig.suptitle('Word Clouds: Before and After Stopword Removal', 
                     fontsize=18, fontweight='bold', y=0.995)
        
        titles = [
            ('Unigrams (with stopwords)', 'Unigrams (no stopwords)'),
            ('Bigrams (with stopwords)', 'Bigrams (no stopwords)'),
            ('Trigrams (with stopwords)', 'Trigrams (no stopwords)')
        ]
        
        for idx, n in enumerate([1, 2, 3]):
            # With stopwords
            ngram_freq = {
                ' '.join(ngram): count 
                for ngram, count in self.ngram_counts[n].most_common(200)
            }
            
            if ngram_freq:
                wc = WordCloud(width=800, height=500, background_color='white',
                              colormap='viridis', max_words=100,
                              font_path=None).generate_from_frequencies(ngram_freq)
                axes[idx, 0].imshow(wc, interpolation='bilinear')
                axes[idx, 0].set_title(titles[idx][0], fontsize=14, fontweight='bold', pad=10)
                axes[idx, 0].axis('off')
            
            # Without stopwords
            ngram_freq_no_stop = {
                ' '.join(ngram): count 
                for ngram, count in self.ngram_counts_no_stop[n].most_common(200)
            }
            
            if ngram_freq_no_stop:
                wc_no_stop = WordCloud(width=800, height=500, background_color='white',
                                      colormap='plasma', max_words=100,
                                      font_path=None).generate_from_frequencies(ngram_freq_no_stop)
                axes[idx, 1].imshow(wc_no_stop, interpolation='bilinear')
                axes[idx, 1].set_title(titles[idx][1], fontsize=14, fontweight='bold', pad=10)
                axes[idx, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('wordclouds_amharic.png', dpi=300, bbox_inches='tight')
        print("✓ Word clouds saved as 'wordclouds_amharic.png'")
        plt.show()
    
    def calculate_sentence_probability(self, sentence: str, n: int = 2, 
                                       smoothing: float = 1e-10) -> Tuple[float, float]:
        """Calculate probability of a sentence using n-gram model with smoothing."""
        tokens = self.preprocess(sentence)
        
        if len(tokens) == 0:
            return 0.0, float('-inf')
        
        if n == 1:
            # Unigram model
            prob = 1.0
            total_unigrams = sum(self.ngram_counts[1].values())
            vocab_size = len(self.ngram_counts[1])
            
            for token in tokens:
                count = self.ngram_counts[1].get((token,), 0)
                token_prob = (count + smoothing) / (total_unigrams + smoothing * vocab_size)
                prob *= token_prob
            
            log_prob = np.log10(prob) if prob > 0 else float('-inf')
            return prob, log_prob
        
        else:
            # N-gram model with add-k smoothing
            prob = 1.0
            vocab_size = len(self.ngram_counts[1])
            
            # Handle beginning of sentence
            for i in range(min(n-1, len(tokens))):
                unigram = (tokens[i],)
                count = self.ngram_counts[1].get(unigram, 0)
                total = sum(self.ngram_counts[1].values())
                token_prob = (count + smoothing) / (total + smoothing * vocab_size)
                prob *= token_prob
            
            # Process n-grams
            for i in range(len(tokens) - n + 1):
                ngram = tuple(tokens[i:i+n])
                context = tuple(tokens[i:i+n-1])
                
                ngram_count = self.ngram_counts[n].get(ngram, 0)
                context_count = self.ngram_counts[n-1].get(context, 0)
                
                if context_count == 0:
                    # Backoff to unigram
                    word = tokens[i+n-1]
                    word_count = self.ngram_counts[1].get((word,), 0)
                    total = sum(self.ngram_counts[1].values())
                    token_prob = (word_count + smoothing) / (total + smoothing * vocab_size)
                else:
                    # Use n-gram probability with smoothing
                    token_prob = (ngram_count + smoothing) / (context_count + smoothing * vocab_size)
                
                prob *= token_prob
            
            log_prob = np.log10(prob) if prob > 0 else float('-inf')
            return prob, log_prob
    
    def evaluate_sentences(self):
        """Evaluate probability of given sentences."""
        print("\n" + "="*70)
        print("TASK 1.6: SENTENCE PROBABILITY EVALUATION")
        print("="*70)
        
        test_sentences = [
            "ኢትዮጵያ ታሪካዊ ሀገር ናት",
            "ኢትዮጵያ በአፍሪካ ይገኛል",
            "አዲስ አበባ ዋና ከተማ ናት",
            "ተማሪዎች መጽሃፍ ያነባሉ"
        ]
        
        for sent_idx, sentence in enumerate(test_sentences, 1):
            print(f"\n{'='*60}")
            print(f"Sentence {sent_idx}: {sentence}")
            print(f"{'='*60}")
            
            # Tokenize to show
            tokens = self.preprocess(sentence)
            print(f"Tokens: {tokens}")
            print(f"Number of tokens: {len(tokens)}")
            
            print(f"\n{'Model':<15} {'Probability':<20} {'Log10 Probability':<20}")
            print("-" * 60)
            
            for n in [1, 2, 3, 4]:
                prob, log_prob = self.calculate_sentence_probability(sentence, n)
                print(f"{n}-gram{'':<9} {prob:<20.4e} {log_prob:<20.4f}")
    
    def generate_random_sentence(self, n: int, length: int = 10, 
                                start_token: str = None) -> str:
        """Generate random sentence using n-gram model."""
        if n == 1:
            # Unigram generation
            words = [word[0] for word in self.ngram_counts[1].keys()]
            probs = [self.ngram_probs[1][(word,)] for word in words]
            generated = np.random.choice(words, size=length, p=probs)
            return ' '.join(generated)
        
        else:
            # N-gram generation
            if start_token is None:
                # Random start from common n-grams
                start_ngram = random.choice(self.ngram_counts[n].most_common(100))[0]
                generated = list(start_ngram)
            else:
                generated = self.preprocess(start_token)
                if len(generated) < n - 1:
                    # Pad with random words
                    words = [word[0] for word in self.ngram_counts[1].keys()]
                    while len(generated) < n - 1:
                        generated.insert(0, random.choice(words))
            
            max_attempts = length * 3  # Prevent infinite loops
            attempts = 0
            
            while len(generated) < length and attempts < max_attempts:
                attempts += 1
                context = tuple(generated[-(n-1):])
                
                # Find all n-grams starting with context
                candidates = []
                for ngram, count in self.ngram_counts[n].items():
                    if ngram[:-1] == context:
                        candidates.append((ngram[-1], count))
                
                if not candidates:
                    # Backoff: choose from common words
                    next_word = random.choice([word[0] for word, _ in self.ngram_counts[1].most_common(100)])
                else:
                    words, counts = zip(*candidates)
                    probs = np.array(counts, dtype=float) / sum(counts)
                    next_word = np.random.choice(words, p=probs)
                
                generated.append(next_word)
            
            return ' '.join(generated[:length])
    
    def demonstrate_generation(self):
        """Generate random sentences with different n values."""
        print("\n" + "="*70)
        print("TASK 1.7: RANDOM SENTENCE GENERATION")
        print("="*70)
        
        print("\nGENERATING SENTENCES WITH DIFFERENT N-GRAM ORDERS\n")
        
        for n in [1, 2, 3, 4]:
            print(f"{'='*60}")
            print(f"{n}-GRAM GENERATED SENTENCES")
            print(f"{'='*60}\n")
            
            for i in range(5):
                sentence = self.generate_random_sentence(n, length=12)
                print(f"  {i+1}. {sentence}\n")
        
        print("="*70)
        print("ANALYSIS: Effect of Increasing N")
        print("="*70)
        print("""
        As n increases, we observe the following patterns:
        
        1-grams (Unigrams):
           - Sentences are completely random
           - No grammatical structure
           - Words have no contextual relationship
           - High diversity but nonsensical
        
        2-grams (Bigrams):
           - Some local coherence appears
           - Word pairs make sense locally
           - But overall sentence structure is still poor
           - Slight improvement in readability
        
        3-grams (Trigrams):
           - Better local context (3-word phrases)
           - More grammatically correct phrases
           - Sentences start to make more sense
           - Better flow between words
        
        4-grams (4-grams):
           - Strong local coherence
           - Sentences may reproduce training data
           - More grammatically correct
           - Less diversity, more memorization
           - Risk of overfitting to training corpus
        
        TRADE-OFF: Higher n → More coherence but less creativity
                   Lower n → More diversity but less coherence
        """)