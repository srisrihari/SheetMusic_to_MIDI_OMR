"""
Quick training test to verify everything works before full training.
"""
import torch
import logging
from config import model_config, data_config, training_config
from model import create_model
from data_preprocessing import create_data_loaders

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def quick_training_test():
    """Run a quick training test with a few batches."""
    print("🧪 Quick Training Test")
    print("=" * 40)
    
    # Load data with smaller settings
    print("📊 Loading data...")
    train_loader, val_loader, test_loader, vocabulary = create_data_loaders(
        primus_dir=data_config.primus_data_dir,
        batch_size=4,
        num_workers=0,
        image_size=(128, 128),  # Smaller for faster testing
        max_sequence_length=256
    )
    
    # Update model config
    model_config.vocab_size = len(vocabulary)
    model_config.image_size = 128
    model_config.max_sequence_length = 256
    
    print(f"✅ Data loaded - Vocab size: {len(vocabulary)}")
    
    # Create model
    print("🏗️  Creating model...")
    model = create_model(model_config)
    device = torch.device('cpu')
    model.to(device)
    
    print(f"✅ Model created - Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    print("🔄 Testing forward pass...")
    
    # Get a batch
    batch = next(iter(train_loader))
    images = batch['image'].to(device)
    tokens = batch['tokens'].to(device)
    
    print(f"   Batch shapes - Images: {images.shape}, Tokens: {tokens.shape}")
    
    # Training forward pass
    model.train()
    logits, loss = model(images, tokens)
    
    print(f"   Training - Logits: {logits.shape}, Loss: {loss.item():.4f}")
    
    # Inference forward pass
    model.eval()
    with torch.no_grad():
        generated = model.generate(images[:2], max_length=20)  # Generate for 2 samples
    
    print(f"   Inference - Generated: {generated.shape}")
    print(f"   Sample tokens: {generated[0, :10].tolist()}")
    
    # Test a few training steps
    print("🏃 Testing training steps...")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    
    for step in range(3):
        optimizer.zero_grad()
        
        logits, loss = model(images, tokens)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        
        print(f"   Step {step+1}: Loss = {loss.item():.4f}")
    
    print("✅ Training steps completed successfully!")
    
    # Test validation
    print("📊 Testing validation...")
    model.eval()
    
    val_batch = next(iter(val_loader))
    val_images = val_batch['image'].to(device)
    val_tokens = val_batch['tokens'].to(device)
    
    with torch.no_grad():
        val_logits, val_loss = model(val_images, val_tokens)
        print(f"   Validation Loss: {val_loss.item():.4f}")
    
    print("✅ All tests passed! Ready for full training.")
    return True

if __name__ == "__main__":
    try:
        success = quick_training_test()
        if success:
            print("\n🎉 Quick training test successful!")
            print("You can now run the full training with: python train.py")
        else:
            print("\n❌ Training test failed")
    except Exception as e:
        print(f"\n❌ Training test failed with error: {e}")
        import traceback
        traceback.print_exc()
