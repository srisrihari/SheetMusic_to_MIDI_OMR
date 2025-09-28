"""
Test script to verify the complete OMR pipeline works correctly.
"""
import os
import sys
import torch
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all imports work correctly."""
    print("🧪 Testing imports...")
    
    try:
        from config import model_config, data_config, training_config
        print("✅ Config imports successful")
        
        from data_preprocessing import PrIMuSVocabulary, create_data_loaders
        print("✅ Data preprocessing imports successful")
        
        from model import create_model
        print("✅ Model imports successful")
        
        from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer
        print("✅ MIDI conversion imports successful")
        
        from evaluation_metrics import OMREvaluator
        print("✅ Evaluation metrics imports successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_vocabulary():
    """Test vocabulary creation and operations."""
    print("\n🧪 Testing vocabulary...")
    
    try:
        from data_preprocessing import PrIMuSVocabulary
        
        # Create vocabulary
        vocab = PrIMuSVocabulary()
        
        # Add some tokens
        test_tokens = ['clef-G2', 'keySignature-CM', 'note-C4_quarter', 'barline']
        for token in test_tokens:
            vocab.add_token(token)
        
        # Test encoding/decoding
        encoded = vocab.encode_sequence(test_tokens)
        decoded = vocab.decode_sequence(encoded)
        
        assert decoded == test_tokens, "Encoding/decoding mismatch"
        print(f"✅ Vocabulary test passed (size: {len(vocab)})")
        
        return True
        
    except Exception as e:
        print(f"❌ Vocabulary test failed: {e}")
        return False

def test_model_creation():
    """Test model creation and forward pass."""
    print("\n🧪 Testing model creation...")
    
    try:
        from config import model_config
        from model import create_model
        
        # Update config for testing
        model_config.vocab_size = 1000
        model_config.image_size = 256
        
        # Create model
        model = create_model(model_config)
        
        # Test forward pass
        batch_size = 2
        images = torch.randn(batch_size, 3, 256, 256)
        target_tokens = torch.randint(0, 1000, (batch_size, 100))
        
        # Training forward pass
        logits, loss = model(images, target_tokens)
        
        assert logits.shape == (batch_size, 99, 1000), f"Wrong logits shape: {logits.shape}"
        assert loss.item() > 0, "Loss should be positive"
        
        # Inference forward pass
        generated = model.generate(images, max_length=50)
        assert generated.shape[0] == batch_size, "Wrong batch size in generation"
        
        print(f"✅ Model test passed (parameters: {sum(p.numel() for p in model.parameters()):,})")
        
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def test_midi_conversion():
    """Test semantic token to MIDI conversion."""
    print("\n🧪 Testing MIDI conversion...")
    
    try:
        from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer
        
        # Create converter
        converter = SemanticToMIDIConverter()
        synthesizer = AudioSynthesizer()
        
        # Test tokens (C major scale)
        test_tokens = [
            'clef-G2',
            'keySignature-CM',
            'timeSignature-4/4',
            'note-C4_quarter',
            'note-D4_quarter',
            'note-E4_quarter',
            'note-F4_quarter',
            'barline'
        ]
        
        # Convert to MIDI
        midi = converter.semantic_tokens_to_midi(test_tokens, "test_output.mid")
        
        # Check MIDI has notes
        assert len(midi.instruments) > 0, "No instruments in MIDI"
        assert len(midi.instruments[0].notes) > 0, "No notes in MIDI"
        
        # Convert to audio
        audio = synthesizer.midi_to_audio(midi, "test_output.wav")
        assert len(audio) > 0, "No audio generated"
        
        print(f"✅ MIDI conversion test passed ({len(midi.instruments[0].notes)} notes, "
              f"{len(audio)/22050:.1f}s audio)")
        
        # Clean up test files
        for file in ["test_output.mid", "test_output.wav"]:
            if os.path.exists(file):
                os.remove(file)
        
        return True
        
    except Exception as e:
        print(f"❌ MIDI conversion test failed: {e}")
        return False

def test_evaluation_metrics():
    """Test evaluation metrics computation."""
    print("\n🧪 Testing evaluation metrics...")
    
    try:
        from data_preprocessing import PrIMuSVocabulary
        from evaluation_metrics import OMREvaluator
        
        # Create dummy vocabulary
        vocab = PrIMuSVocabulary()
        tokens = ['clef-G2', 'note-C4_quarter', 'note-D4_quarter', 'barline']
        for token in tokens:
            vocab.add_token(token)
        
        # Create evaluator
        evaluator = OMREvaluator(vocab)
        
        # Test data
        predictions = [
            [1, 4, 5, 6, 7, 2],  # Perfect match
            [1, 4, 5, 5, 7, 2],  # One error
        ]
        
        targets = [
            [1, 4, 5, 6, 7, 2],  # Target for first
            [1, 4, 5, 6, 7, 2],  # Target for second
        ]
        
        # Compute metrics
        metrics = evaluator.compute_metrics(predictions, targets)
        
        # Check metrics are reasonable
        assert 0 <= metrics['symbol_accuracy'] <= 1, "Symbol accuracy out of range"
        assert 0 <= metrics['sequence_accuracy'] <= 1, "Sequence accuracy out of range"
        assert metrics['edit_distance'] >= 0, "Edit distance should be non-negative"
        
        print(f"✅ Evaluation metrics test passed (symbol acc: {metrics['symbol_accuracy']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"❌ Evaluation metrics test failed: {e}")
        return False

def test_primus_data_loading():
    """Test PrIMuS data loading if dataset is available."""
    print("\n🧪 Testing PrIMuS data loading...")
    
    try:
        from config import data_config
        from data_preprocessing import load_primus_data
        
        primus_path = data_config.primus_data_dir
        
        if not os.path.exists(primus_path):
            print(f"⚠️  PrIMuS dataset not found at {primus_path}")
            print("   This is expected if you haven't set up the dataset yet")
            return True
        
        # Try to load a small sample
        data_samples, vocabulary = load_primus_data(primus_path)
        
        if len(data_samples) == 0:
            print("⚠️  No valid samples found in PrIMuS dataset")
            return True
        
        print(f"✅ PrIMuS data loading test passed ({len(data_samples)} samples, "
              f"vocab size: {len(vocabulary)})")
        
        return True
        
    except Exception as e:
        print(f"❌ PrIMuS data loading test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🎼 Final OMR Pipeline Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_vocabulary,
        test_model_creation,
        test_midi_conversion,
        test_evaluation_metrics,
        test_primus_data_loading,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
    
    print("\n" + "=" * 50)
    print(f"🏁 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Set up PrIMuS dataset in the correct location")
        print("2. Run: python train.py")
        print("3. After training: python inference.py --model_path models/best_model.pt --image_path your_image.png")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
