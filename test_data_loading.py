"""
Quick test to verify data loading works correctly.
"""
import torch
from config import data_config
from data_preprocessing import create_data_loaders

def test_data_loading():
    """Test that data loading works without batch size errors."""
    print("🧪 Testing data loading with fixed batch collation...")
    
    try:
        # Create data loaders with small batch size for testing
        train_loader, val_loader, test_loader, vocabulary = create_data_loaders(
            primus_dir=data_config.primus_data_dir,
            batch_size=4,  # Small batch for testing
            num_workers=0,  # No multiprocessing
            image_size=data_config.image_size,
            max_sequence_length=512  # Smaller for testing
        )
        
        print(f"✅ Data loaders created successfully")
        print(f"   - Train batches: {len(train_loader)}")
        print(f"   - Val batches: {len(val_loader)}")
        print(f"   - Vocabulary size: {len(vocabulary)}")
        
        # Test loading a few batches
        print("\n🧪 Testing batch loading...")
        
        for i, batch in enumerate(train_loader):
            if i >= 3:  # Test first 3 batches
                break
            
            print(f"   Batch {i+1}:")
            print(f"     - Image shape: {batch['image'].shape}")
            print(f"     - Tokens shape: {batch['tokens'].shape}")
            print(f"     - Sequence lengths: {batch['sequence_length'].tolist()}")
            
            # Verify all tensors have consistent batch size
            batch_size = batch['image'].shape[0]
            assert batch['tokens'].shape[0] == batch_size, "Inconsistent batch size"
            assert len(batch['image_path']) == batch_size, "Inconsistent path list size"
            
        print("✅ Batch loading test passed!")
        
        # Test validation loader
        print("\n🧪 Testing validation loader...")
        val_batch = next(iter(val_loader))
        print(f"   Val batch - Image: {val_batch['image'].shape}, Tokens: {val_batch['tokens'].shape}")
        
        print("✅ All data loading tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Data loading test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_loading()
    if success:
        print("\n🎉 Data loading is working correctly! Ready for training.")
    else:
        print("\n⚠️  Data loading issues detected. Please check the errors above.")
