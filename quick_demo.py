#!/usr/bin/env python3
"""
Quick demo script for testing the image-to-MIDI pipeline.
No command line arguments needed - just run and it will process a sample.
"""

import os
import torch
from PIL import Image
import numpy as np
from pathlib import Path
from datetime import datetime

# Import project modules
from config import model_config, data_config
from model import create_model
from data_preprocessing import PrIMuSVocabulary, get_transforms
from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer

def quick_test_pipeline():
    """Quick test of the complete pipeline."""
    print("🎼 Quick OMR Pipeline Demo")
    print("=" * 50)
    
    # Configuration
    model_path = "best_model.pt"
    if not os.path.exists(model_path):
        model_path = "models/best_model.pt"
    
    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        print("Expected: best_model.pt or models/best_model.pt")
        print("Make sure you have trained the model first with: python train.py")
        return False
    
    # Check for sample images (from PrIMuS or inference outputs)
    sample_image = None
    
    # Look for images in various locations
    possible_images = [
        # Existing inference outputs
        *Path("inference_outputs").glob("*.png"),
        # PrIMuS dataset samples (if available)
        *Path(data_config.primus_data_dir).glob("**/*.png"),
        # Evaluation samples
        *Path("evaluation_samples").glob("*.png")
    ]
    
    if possible_images:
        sample_image = str(possible_images[0])
        print(f"📷 Using sample image: {sample_image}")
    else:
        print("❌ No sample images found!")
        print("Try placing a sheet music PNG file in the current directory")
        return False
    
    try:
        # Step 1: Load model
        print("\n🧠 Loading trained model...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device)
        
        # Load vocabulary
        vocab_dict = checkpoint['vocab']
        vocabulary = PrIMuSVocabulary()
        vocabulary.token_to_id = vocab_dict
        vocabulary.id_to_token = {int(v): k for k, v in vocab_dict.items()}
        
        # Create model
        model_config.vocab_size = len(vocabulary)
        model = create_model(model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"✅ Model loaded ({len(vocabulary)} vocab, {device})")
        
        # Step 2: Process image
        print("\n📷 Processing image...")
        transform = get_transforms("test", data_config.image_size)
        
        image = Image.open(sample_image).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        print(f"✅ Image preprocessed: {image_tensor.shape}")
        
        # Step 3: Generate tokens
        print("\n🔄 Generating semantic tokens...")
        
        with torch.no_grad():
            generated_tokens = model.generate(image_tensor, max_length=256)
        
        # Convert to semantic strings
        token_ids = generated_tokens[0].cpu().numpy().tolist()
        semantic_tokens = []
        
        for token_id in token_ids:
            token = vocabulary.id_to_token.get(token_id, '<UNK>')
            if token == '<END>':
                break
            if token not in ['<PAD>', '<START>', '<UNK>']:
                semantic_tokens.append(token)
        
        print(f"✅ Generated {len(semantic_tokens)} tokens")
        print(f"First 10 tokens: {semantic_tokens[:10]}")
        
        # Step 4: Convert to MIDI
        print("\n🎵 Converting to MIDI...")
        
        midi_converter = SemanticToMIDIConverter()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        midi_path = f"demo_output_{timestamp}.mid"
        
        midi = midi_converter.semantic_tokens_to_midi(semantic_tokens, midi_path)
        num_notes = len(midi.instruments[0].notes) if midi.instruments else 0
        
        print(f"✅ MIDI created: {num_notes} notes, saved to {midi_path}")
        
        # Step 5: Convert to audio
        print("\n🔊 Converting to audio...")
        
        audio_synthesizer = AudioSynthesizer()
        audio_path = f"demo_output_{timestamp}.wav"
        audio = audio_synthesizer.midi_to_audio(midi, audio_path)
        duration = len(audio) / audio_synthesizer.sample_rate
        
        print(f"✅ Audio created: {duration:.2f}s, saved to {audio_path}")
        
        # Step 6: Save semantic tokens
        semantic_path = f"demo_output_{timestamp}.semantic"
        with open(semantic_path, 'w') as f:
            f.write('\t'.join(semantic_tokens))
        
        print(f"✅ Semantic tokens saved to {semantic_path}")
        
        # Final summary
        print("\n" + "="*50)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("="*50)
        print(f"📁 Output files:")
        print(f"   • {semantic_path} ({len(semantic_tokens)} tokens)")
        print(f"   • {midi_path} ({num_notes} notes)")
        print(f"   • {audio_path} ({duration:.2f}s)")
        print(f"\n🎼 Sample semantic tokens:")
        for i, token in enumerate(semantic_tokens[:8]):
            print(f"   {i+1}. {token}")
        if len(semantic_tokens) > 8:
            print(f"   ... and {len(semantic_tokens)-8} more")
        
        print(f"\n🎯 Try playing {audio_path} to hear the generated music!")
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def programmatic_example():
    """Example of using the pipeline programmatically."""
    from test_image_to_midi import SimpleOMRTest
    
    # Initialize
    test = SimpleOMRTest("best_model.pt")
    
    # Process image
    results = test.test_complete_pipeline(
        image_path="your_sheet_music.png",
        output_prefix="my_output",
        save_audio=True
    )
    
    if results['success']:
        print(f"Generated {results['num_tokens']} tokens → {results['num_notes']} notes")
        return results['midi_file'], results['audio_file']
    else:
        print(f"Failed: {results['error']}")
        return None, None

if __name__ == "__main__":
    success = quick_test_pipeline()
    
    if success:
        print("\n💡 To run on your own image:")
        print("   python test_image_to_midi.py --image_path your_image.png")
        print("\n💡 For programmatic use:")
        print("   from quick_demo import programmatic_example")
        print("   midi_file, audio_file = programmatic_example()")
    else:
        print("\n🔧 Troubleshooting:")
        print("   1. Make sure best_model.pt exists (run python train.py first)")
        print("   2. Check that all dependencies are installed (pip install -r requirements.txt)")
        print("   3. Ensure you have sample images available")
