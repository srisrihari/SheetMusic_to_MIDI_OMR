#!/usr/bin/env python3
"""
Simple test script to demonstrate image → semantic tokens → MIDI pipeline
using the trained best_model.pt

Usage:
    python test_image_to_midi.py --image_path /path/to/sheet_music.png
    python test_image_to_midi.py --image_path /path/to/sheet_music.png --no_audio
"""

import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import argparse
import json
from datetime import datetime
from pathlib import Path
import logging

# Import project modules
from config import model_config, data_config
from model import create_model
from data_preprocessing import PrIMuSVocabulary, get_transforms
from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class SimpleOMRTest:
    """Simple test class for image-to-MIDI pipeline."""
    
    def __init__(self, model_path="best_model.pt"):
        """Initialize the test with model loading."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Resolve model path
        if not os.path.isabs(model_path):
            model_path = os.path.join("models", model_path)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load model and vocabulary
        self.model, self.vocabulary = self._load_model_and_vocab(model_path)
        
        # Initialize converters
        self.midi_converter = SemanticToMIDIConverter()
        self.audio_synthesizer = AudioSynthesizer()
        
        # Image preprocessing
        self.transform = get_transforms("test", data_config.image_size)
        
        logger.info("✅ Model and converters loaded successfully!")
    
    def _load_model_and_vocab(self, model_path):
        """Load model and vocabulary from checkpoint."""
        logger.info(f"Loading model from: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract vocabulary
        if 'vocab' in checkpoint:
            vocab_dict = checkpoint['vocab']
            vocabulary = PrIMuSVocabulary()
            vocabulary.token_to_id = vocab_dict
            vocabulary.id_to_token = {int(v): k for k, v in vocab_dict.items()}
            vocabulary.next_id = len(vocab_dict)
            logger.info(f"Vocabulary loaded: {len(vocabulary)} tokens")
        else:
            raise ValueError("No vocabulary found in checkpoint")
        
        # Update model config with vocabulary size
        model_config.vocab_size = len(vocabulary)
        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                if hasattr(model_config, key):
                    setattr(model_config, key, value)
        
        # Create and load model
        model = create_model(model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        logger.info(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
        
        return model, vocabulary
    
    def preprocess_image(self, image_path):
        """Load and preprocess image for model input."""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            logger.info(f"Loaded image: {image.size[0]}×{image.size[1]} pixels")
            
            # Apply transforms (resize, normalize, etc.)
            image_tensor = self.transform(image)
            
            # Add batch dimension
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            logger.info(f"Preprocessed to: {image_tensor.shape}")
            return image_tensor
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def generate_semantic_tokens(self, image_tensor, max_length=512):
        """Generate semantic tokens from preprocessed image."""
        try:
            logger.info("Generating semantic tokens...")
            
            with torch.no_grad():
                # Generate token sequence
                generated_tokens = self.model.generate(image_tensor, max_length=max_length)
            
            # Convert to semantic token strings
            if generated_tokens.dim() > 1:
                generated_tokens = generated_tokens[0]  # Take first sample
            
            token_ids = generated_tokens.cpu().numpy().tolist()
            semantic_tokens = []
            
            for token_id in token_ids:
                token = self.vocabulary.id_to_token.get(token_id, '<UNK>')
                
                # Stop at end token
                if token == '<END>':
                    break
                
                # Skip special tokens
                if token not in ['<PAD>', '<START>', '<UNK>']:
                    semantic_tokens.append(token)
            
            logger.info(f"Generated {len(semantic_tokens)} semantic tokens")
            return semantic_tokens
            
        except Exception as e:
            logger.error(f"Error generating tokens: {e}")
            raise
    
    def convert_to_midi(self, semantic_tokens, output_path=None):
        """Convert semantic tokens to MIDI file."""
        try:
            if not semantic_tokens:
                logger.warning("No semantic tokens to convert")
                return None
            
            logger.info("Converting to MIDI...")
            
            # Generate output path if not provided
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"test_output_{timestamp}.mid"
            
            # Convert to MIDI
            midi = self.midi_converter.semantic_tokens_to_midi(semantic_tokens, output_path)
            
            num_notes = len(midi.instruments[0].notes) if midi.instruments else 0
            logger.info(f"MIDI created: {num_notes} notes, saved to {output_path}")
            
            return midi, output_path
            
        except Exception as e:
            logger.error(f"Error converting to MIDI: {e}")
            return None, None
    
    def convert_to_audio(self, midi, output_path=None):
        """Convert MIDI to audio file."""
        try:
            if midi is None:
                logger.warning("No MIDI to convert to audio")
                return None
            
            logger.info("Converting to audio...")
            
            # Generate output path if not provided
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"test_output_{timestamp}.wav"
            
            # Convert to audio
            audio = self.audio_synthesizer.midi_to_audio(midi, output_path)
            duration = len(audio) / self.audio_synthesizer.sample_rate
            
            logger.info(f"Audio created: {duration:.2f}s, saved to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error converting to audio: {e}")
            return None
    
    def test_complete_pipeline(self, image_path, output_prefix=None, save_audio=True):
        """Run the complete pipeline and return results."""
        try:
            # Generate output prefix
            if output_prefix is None:
                image_name = Path(image_path).stem
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_prefix = f"test_{image_name}_{timestamp}"
            
            print("\n" + "="*60)
            print("🎼 SHEET MUSIC TO MIDI TEST PIPELINE")
            print("="*60)
            print(f"Input image: {image_path}")
            print(f"Output prefix: {output_prefix}")
            print("")
            
            # Step 1: Preprocess image
            print("📷 Step 1: Loading and preprocessing image...")
            image_tensor = self.preprocess_image(image_path)
            
            # Step 2: Generate semantic tokens
            print("🧠 Step 2: Generating semantic tokens with ViT model...")
            semantic_tokens = self.generate_semantic_tokens(image_tensor)
            
            # Step 3: Convert to MIDI
            print("🎵 Step 3: Converting semantic tokens to MIDI...")
            midi_path = f"{output_prefix}.mid"
            midi, midi_file = self.convert_to_midi(semantic_tokens, midi_path)
            
            # Step 4: Convert to audio (optional)
            audio_file = None
            if save_audio and midi is not None:
                print("🔊 Step 4: Converting MIDI to audio...")
                audio_path = f"{output_prefix}.wav"
                audio_file = self.convert_to_audio(midi, audio_path)
            
            # Step 5: Save semantic tokens
            print("💾 Step 5: Saving semantic tokens...")
            semantic_path = f"{output_prefix}.semantic"
            with open(semantic_path, 'w') as f:
                f.write('\t'.join(semantic_tokens))
            
            # Results summary
            results = {
                'success': True,
                'image_path': image_path,
                'semantic_tokens': semantic_tokens,
                'num_tokens': len(semantic_tokens),
                'semantic_file': semantic_path,
                'midi_file': midi_file,
                'audio_file': audio_file,
                'num_notes': len(midi.instruments[0].notes) if midi and midi.instruments else 0
            }
            
            print("\n" + "="*60)
            print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"📊 Results Summary:")
            print(f"   • Semantic tokens generated: {results['num_tokens']}")
            print(f"   • MIDI notes created: {results['num_notes']}")
            print(f"   • Files created:")
            print(f"     - Tokens: {semantic_path}")
            print(f"     - MIDI: {midi_file}")
            if audio_file:
                print(f"     - Audio: {audio_file}")
            
            print(f"\n🎼 First 10 semantic tokens:")
            for i, token in enumerate(semantic_tokens[:10]):
                print(f"   {i+1:2d}. {token}")
            
            if len(semantic_tokens) > 10:
                print(f"   ... and {len(semantic_tokens)-10} more tokens")
            
            print("\n" + "="*60)
            
            return results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'success': False,
                'error': str(e),
                'image_path': image_path
            }

def main():
    """Main test function with command line interface."""
    parser = argparse.ArgumentParser(description='Test Image-to-MIDI Pipeline')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input sheet music image')
    parser.add_argument('--model_path', type=str, default='best_model.pt',
                       help='Path to trained model (default: best_model.pt)')
    parser.add_argument('--output_prefix', type=str,
                       help='Output file prefix (auto-generated if not provided)')
    parser.add_argument('--no_audio', action='store_true',
                       help='Skip audio generation')
    parser.add_argument('--max_tokens', type=int, default=512,
                       help='Maximum tokens to generate (default: 512)')
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.image_path):
        print(f"❌ Error: Image file not found: {args.image_path}")
        return
    
    try:
        # Initialize test
        print("🚀 Initializing OMR test pipeline...")
        test = SimpleOMRTest(args.model_path)
        
        # Run pipeline
        results = test.test_complete_pipeline(
            args.image_path,
            args.output_prefix,
            save_audio=not args.no_audio
        )
        
        if results['success']:
            print("\n🎉 Test completed successfully!")
            print("You can now play the generated MIDI and audio files.")
        else:
            print(f"\n❌ Test failed: {results['error']}")
            
    except Exception as e:
        print(f"❌ Test initialization failed: {e}")
        print("Make sure best_model.pt exists and all dependencies are installed.")

if __name__ == "__main__":
    main()
