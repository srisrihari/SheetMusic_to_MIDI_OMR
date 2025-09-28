"""
Evaluation metrics for Optical Music Recognition (OMR).
Implements proper OMR-specific evaluation metrics including symbol accuracy,
sequence accuracy, and edit distance.
"""
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
import logging
from collections import Counter
import editdistance

logger = logging.getLogger(__name__)

class OMREvaluator:
    """Evaluator for OMR tasks with comprehensive metrics."""
    
    def __init__(self, vocabulary):
        """
        Initialize evaluator.
        
        Args:
            vocabulary: PrIMuS vocabulary object
        """
        self.vocabulary = vocabulary
        self.special_tokens = {'<PAD>', '<START>', '<END>', '<UNK>'}
    
    def clean_sequence(self, sequence: List[int]) -> List[int]:
        """
        Clean sequence by removing special tokens.
        
        Args:
            sequence: List of token IDs
            
        Returns:
            Cleaned sequence
        """
        cleaned = []
        for token_id in sequence:
            token = self.vocabulary.id_to_token.get(token_id, '<UNK>')
            
            # Stop at end token
            if token == '<END>':
                break
            
            # Skip special tokens
            if token not in self.special_tokens:
                cleaned.append(token_id)
        
        return cleaned
    
    def compute_symbol_accuracy(self, predictions: List[List[int]], targets: List[List[int]]) -> float:
        """
        Compute symbol-level accuracy (token-level accuracy).
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
            
        Returns:
            Symbol accuracy as float between 0 and 1
        """
        total_symbols = 0
        correct_symbols = 0
        
        for pred_seq, target_seq in zip(predictions, targets):
            # Clean sequences
            pred_clean = self.clean_sequence(pred_seq)
            target_clean = self.clean_sequence(target_seq)
            
            # Compare symbol by symbol
            min_len = min(len(pred_clean), len(target_clean))
            max_len = max(len(pred_clean), len(target_clean))
            
            # Count correct symbols in overlapping region
            for i in range(min_len):
                if pred_clean[i] == target_clean[i]:
                    correct_symbols += 1
            
            total_symbols += max_len
        
        return correct_symbols / total_symbols if total_symbols > 0 else 0.0
    
    def compute_sequence_accuracy(self, predictions: List[List[int]], targets: List[List[int]]) -> float:
        """
        Compute sequence-level accuracy (exact match accuracy).
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
            
        Returns:
            Sequence accuracy as float between 0 and 1
        """
        total_sequences = len(predictions)
        correct_sequences = 0
        
        for pred_seq, target_seq in zip(predictions, targets):
            # Clean sequences
            pred_clean = self.clean_sequence(pred_seq)
            target_clean = self.clean_sequence(target_seq)
            
            # Check if sequences are exactly the same
            if pred_clean == target_clean:
                correct_sequences += 1
        
        return correct_sequences / total_sequences if total_sequences > 0 else 0.0
    
    def compute_edit_distance(self, predictions: List[List[int]], targets: List[List[int]]) -> float:
        """
        Compute normalized edit distance (Levenshtein distance).
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
            
        Returns:
            Average normalized edit distance (lower is better)
        """
        total_distance = 0.0
        total_sequences = len(predictions)
        
        for pred_seq, target_seq in zip(predictions, targets):
            # Clean sequences
            pred_clean = self.clean_sequence(pred_seq)
            target_clean = self.clean_sequence(target_seq)
            
            # Compute edit distance
            distance = editdistance.eval(pred_clean, target_clean)
            
            # Normalize by maximum sequence length
            max_len = max(len(pred_clean), len(target_clean), 1)
            normalized_distance = distance / max_len
            
            total_distance += normalized_distance
        
        return total_distance / total_sequences if total_sequences > 0 else 0.0
    
    def compute_token_level_metrics(self, predictions: List[List[int]], targets: List[List[int]]) -> Dict[str, float]:
        """
        Compute detailed token-level metrics including precision, recall, F1.
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
            
        Returns:
            Dictionary of metrics
        """
        # Flatten all sequences and count tokens
        all_pred_tokens = []
        all_target_tokens = []
        
        for pred_seq, target_seq in zip(predictions, targets):
            pred_clean = self.clean_sequence(pred_seq)
            target_clean = self.clean_sequence(target_seq)
            
            all_pred_tokens.extend(pred_clean)
            all_target_tokens.extend(target_clean)
        
        # Count token frequencies
        pred_counter = Counter(all_pred_tokens)
        target_counter = Counter(all_target_tokens)
        
        # Get all unique tokens
        all_tokens = set(all_pred_tokens + all_target_tokens)
        
        # Compute per-token metrics
        token_metrics = {}
        for token_id in all_tokens:
            pred_count = pred_counter[token_id]
            target_count = target_counter[token_id]
            
            # True positives, false positives, false negatives
            tp = min(pred_count, target_count)
            fp = max(0, pred_count - target_count)
            fn = max(0, target_count - pred_count)
            
            # Precision, recall, F1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            token_name = self.vocabulary.id_to_token.get(token_id, f'token_{token_id}')
            token_metrics[token_name] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'count_pred': pred_count,
                'count_target': target_count
            }
        
        # Compute macro averages
        precisions = [m['precision'] for m in token_metrics.values()]
        recalls = [m['recall'] for m in token_metrics.values()]
        f1_scores = [m['f1'] for m in token_metrics.values()]
        
        return {
            'macro_precision': np.mean(precisions) if precisions else 0.0,
            'macro_recall': np.mean(recalls) if recalls else 0.0,
            'macro_f1': np.mean(f1_scores) if f1_scores else 0.0,
            'token_metrics': token_metrics
        }
    
    def compute_musical_metrics(self, predictions: List[List[int]], targets: List[List[int]]) -> Dict[str, float]:
        """
        Compute music-specific metrics like note accuracy, rhythm accuracy.
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
            
        Returns:
            Dictionary of musical metrics
        """
        note_correct = 0
        note_total = 0
        rhythm_correct = 0
        rhythm_total = 0
        
        for pred_seq, target_seq in zip(predictions, targets):
            pred_clean = self.clean_sequence(pred_seq)
            target_clean = self.clean_sequence(target_seq)
            
            # Convert to token strings for analysis
            pred_tokens = [self.vocabulary.id_to_token.get(tid, '<UNK>') for tid in pred_clean]
            target_tokens = [self.vocabulary.id_to_token.get(tid, '<UNK>') for tid in target_clean]
            
            # Extract notes and rhythms
            pred_notes = [t for t in pred_tokens if t.startswith('note-')]
            target_notes = [t for t in target_tokens if t.startswith('note-')]
            
            # Compare notes (pitch accuracy)
            min_notes = min(len(pred_notes), len(target_notes))
            for i in range(min_notes):
                # Extract pitch part (before underscore)
                pred_pitch = pred_notes[i].split('_')[0] if '_' in pred_notes[i] else pred_notes[i]
                target_pitch = target_notes[i].split('_')[0] if '_' in target_notes[i] else target_notes[i]
                
                if pred_pitch == target_pitch:
                    note_correct += 1
                note_total += 1
            
            # Compare rhythms (duration accuracy)
            for i in range(min_notes):
                # Extract duration part (after underscore)
                pred_duration = pred_notes[i].split('_')[1] if '_' in pred_notes[i] else 'unknown'
                target_duration = target_notes[i].split('_')[1] if '_' in target_notes[i] else 'unknown'
                
                if pred_duration == target_duration:
                    rhythm_correct += 1
                rhythm_total += 1
        
        return {
            'note_accuracy': note_correct / note_total if note_total > 0 else 0.0,
            'rhythm_accuracy': rhythm_correct / rhythm_total if rhythm_total > 0 else 0.0,
            'total_notes_predicted': note_total
        }
    
    def compute_metrics(self, predictions: List[List[int]], targets: List[List[int]]) -> Dict[str, float]:
        """
        Compute all OMR evaluation metrics.
        
        Args:
            predictions: List of predicted sequences (as numpy arrays or lists)
            targets: List of target sequences (as numpy arrays or lists)
            
        Returns:
            Dictionary containing all computed metrics
        """
        # Convert numpy arrays to lists if needed
        if isinstance(predictions[0], np.ndarray):
            predictions = [pred.tolist() for pred in predictions]
        if isinstance(targets[0], np.ndarray):
            targets = [target.tolist() for target in targets]
        
        logger.info(f"Computing metrics for {len(predictions)} sequences")
        
        # Basic metrics
        symbol_accuracy = self.compute_symbol_accuracy(predictions, targets)
        sequence_accuracy = self.compute_sequence_accuracy(predictions, targets)
        edit_distance = self.compute_edit_distance(predictions, targets)
        
        # Token-level metrics
        token_metrics = self.compute_token_level_metrics(predictions, targets)
        
        # Musical metrics
        musical_metrics = self.compute_musical_metrics(predictions, targets)
        
        # Combine all metrics
        all_metrics = {
            'symbol_accuracy': symbol_accuracy,
            'sequence_accuracy': sequence_accuracy,
            'edit_distance': edit_distance,
            'macro_precision': token_metrics['macro_precision'],
            'macro_recall': token_metrics['macro_recall'],
            'macro_f1': token_metrics['macro_f1'],
            'note_accuracy': musical_metrics['note_accuracy'],
            'rhythm_accuracy': musical_metrics['rhythm_accuracy'],
            'total_notes': musical_metrics['total_notes_predicted']
        }
        
        logger.info(f"Metrics computed - Symbol Acc: {symbol_accuracy:.4f}, "
                   f"Sequence Acc: {sequence_accuracy:.4f}, "
                   f"Edit Distance: {edit_distance:.4f}")
        
        return all_metrics
    
    def print_detailed_report(self, predictions: List[List[int]], targets: List[List[int]]):
        """
        Print a detailed evaluation report.
        
        Args:
            predictions: List of predicted sequences
            targets: List of target sequences
        """
        metrics = self.compute_metrics(predictions, targets)
        token_metrics = self.compute_token_level_metrics(predictions, targets)
        
        print("\n" + "="*60)
        print("DETAILED OMR EVALUATION REPORT")
        print("="*60)
        
        print(f"\n📊 OVERALL METRICS:")
        print(f"   Symbol Accuracy:    {metrics['symbol_accuracy']:.4f}")
        print(f"   Sequence Accuracy:  {metrics['sequence_accuracy']:.4f}")
        print(f"   Edit Distance:      {metrics['edit_distance']:.4f}")
        print(f"   Macro Precision:    {metrics['macro_precision']:.4f}")
        print(f"   Macro Recall:       {metrics['macro_recall']:.4f}")
        print(f"   Macro F1:          {metrics['macro_f1']:.4f}")
        
        print(f"\n🎵 MUSICAL METRICS:")
        print(f"   Note Accuracy:      {metrics['note_accuracy']:.4f}")
        print(f"   Rhythm Accuracy:    {metrics['rhythm_accuracy']:.4f}")
        print(f"   Total Notes:        {metrics['total_notes']}")
        
        print(f"\n📈 TOP PERFORMING TOKENS:")
        # Sort tokens by F1 score
        sorted_tokens = sorted(
            token_metrics['token_metrics'].items(),
            key=lambda x: x[1]['f1'],
            reverse=True
        )
        
        for i, (token_name, token_data) in enumerate(sorted_tokens[:10]):
            if token_data['count_target'] > 0:  # Only show tokens that appear in targets
                print(f"   {i+1:2d}. {token_name:<20} F1: {token_data['f1']:.3f} "
                      f"(P: {token_data['precision']:.3f}, R: {token_data['recall']:.3f})")
        
        print("\n" + "="*60)

def test_evaluator():
    """Test the evaluator with sample data."""
    # Create a dummy vocabulary
    class DummyVocab:
        def __init__(self):
            self.token_to_id = {
                '<PAD>': 0, '<START>': 1, '<END>': 2, '<UNK>': 3,
                'clef-G2': 4, 'note-C4_quarter': 5, 'note-D4_quarter': 6,
                'note-E4_quarter': 7, 'barline': 8
            }
            self.id_to_token = {v: k for k, v in self.token_to_id.items()}
    
    vocab = DummyVocab()
    evaluator = OMREvaluator(vocab)
    
    # Sample predictions and targets
    predictions = [
        [1, 4, 5, 6, 7, 8, 2],  # Perfect match
        [1, 4, 5, 5, 7, 8, 2],  # One error
        [1, 4, 5, 6, 2]         # Shorter sequence
    ]
    
    targets = [
        [1, 4, 5, 6, 7, 8, 2],  # Perfect match
        [1, 4, 5, 6, 7, 8, 2],  # Target for second prediction
        [1, 4, 5, 6, 7, 8, 2]   # Target for third prediction
    ]
    
    # Compute metrics
    metrics = evaluator.compute_metrics(predictions, targets)
    
    print("🧪 Evaluator Test Results:")
    for key, value in metrics.items():
        print(f"   {key}: {value:.4f}")
    
    # Print detailed report
    evaluator.print_detailed_report(predictions, targets)

if __name__ == "__main__":
    test_evaluator()
