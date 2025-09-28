#!/usr/bin/env python3
"""
Minimal test showing just the core model inference functionality.
Perfect for understanding the essential components.
"""

import torch
from PIL import Image
import torchvision.transforms as transforms

def minimal_inference_test(image_path="sample.png", model_path="best_model.pt"):
    """
    Minimal example showing core model inference.
    
    Args:
        image_path: Path to sheet music image
        model_path: Path to trained model checkpoint
    """
    print("🔬 Minimal Model Test")
    print("-" * 30)
    
    # Load model and vocabulary
    print("📦 Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not torch.cuda.is_available():
        checkpoint = torch.load(model_path, map_location='cpu')
    else:
        checkpoint = torch.load(model_path)
    
    # Extract vocabulary
    vocab = checkpoint['vocab']
    id_to_token = {int(v): k for k, v in vocab.items()}
    
    # Create model (import here to avoid dependency issues)
    from config import model_config
    from model import create_model
    
    model_config.vocab_size = len(vocab)
    model = create_model(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded: {len(vocab)} vocab size, {device}")
    
    # Preprocess image
    print("🖼️  Processing image...")
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        print(f"✅ Image processed: {image_tensor.shape}")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return
    
    # Generate tokens
    print("🧠 Generating tokens...")
    
    with torch.no_grad():
        generated = model.generate(image_tensor, max_length=128)
    
    # Decode tokens
    token_ids = generated[0].cpu().numpy().tolist()
    tokens = []
    
    for token_id in token_ids:
        token = id_to_token.get(token_id, '<UNK>')
        if token == '<END>':
            break
        if token not in ['<PAD>', '<START>', '<UNK>']:
            tokens.append(token)
    
    print(f"✅ Generated {len(tokens)} tokens")
    
    # Show results
    print("\n📋 Generated Semantic Tokens:")
    for i, token in enumerate(tokens[:15]):
        print(f"  {i+1:2d}. {token}")
    
    if len(tokens) > 15:
        print(f"  ... and {len(tokens)-15} more tokens")
    
    # Quick analysis
    note_tokens = [t for t in tokens if t.startswith('note-')]
    clef_tokens = [t for t in tokens if t.startswith('clef-')]
    key_tokens = [t for t in tokens if t.startswith('keySignature-')]
    
    print(f"\n📊 Token Analysis:")
    print(f"  • Notes: {len(note_tokens)}")
    print(f"  • Clefs: {len(clef_tokens)}")
    print(f"  • Key signatures: {len(key_tokens)}")
    print(f"  • Total: {len(tokens)}")
    
    # Save tokens to file
    output_file = f"minimal_test_output.semantic"
    with open(output_file, 'w') as f:
        f.write('\t'.join(tokens))
    
    print(f"\n💾 Tokens saved to: {output_file}")
    
    return tokens

def test_with_dummy_image():
    """Test with a simple dummy image if no real image available."""
    print("🎭 Creating dummy test image...")
    
    # Create a simple test image (white with black staff lines)
    import numpy as np
    
    # Create 256x256 white image
    img_array = np.ones((256, 256, 3), dtype=np.uint8) * 255
    
    # Add some black horizontal lines (staff lines)
    for y in [80, 100, 120, 140, 160]:
        img_array[y:y+2, :] = 0  # Black staff lines
    
    # Add some vertical marks (notes)
    for x in [50, 100, 150, 200]:
        img_array[110:130, x:x+8] = 0  # Note heads
    
    # Save as PNG
    dummy_path = "dummy_sheet_music.png"
    Image.fromarray(img_array).save(dummy_path)
    print(f"✅ Dummy image created: {dummy_path}")
    
    return dummy_path

if __name__ == "__main__":
    # Try to find an existing image or create a dummy one
    test_image = None
    
    # Look for existing images
    possible_images = [
        # Current directory
        *Path(".").glob("*.png"),
        # Inference outputs
        *Path("inference_outputs").glob("*.png"),
        # Evaluation samples  
        *Path("evaluation_samples").glob("*.png")
    ]
    
    if possible_images:
        test_image = str(possible_images[0])
        print(f"🖼️  Found test image: {test_image}")
    else:
        test_image = test_with_dummy_image()
    
    # Run the test
    try:
        tokens = minimal_inference_test(test_image)
        
        if tokens:
            print("\n🎉 Minimal test completed successfully!")
            print("\nNext steps:")
            print("  1. Check minimal_test_output.semantic for generated tokens")
            print("  2. Run full pipeline: python test_image_to_midi.py --image_path", test_image)
            print("  3. Or use quick demo: python quick_demo.py")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("\nTroubleshooting:")
        print("  1. Ensure model is trained: python train.py")
        print("  2. Check dependencies: pip install -r requirements.txt")
        print("  3. Verify image format (PNG/JPG supported)")
