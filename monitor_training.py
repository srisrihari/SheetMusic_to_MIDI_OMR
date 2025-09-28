"""
Monitor the training progress in real-time.
"""
import time
import os
import json
from pathlib import Path

def monitor_training():
    """Monitor training progress by watching the log file and model checkpoints."""
    log_file = "training.log"
    models_dir = "models"
    
    print("🔍 Training Monitor")
    print("=" * 50)
    
    if not os.path.exists(log_file):
        print("❌ Training log file not found. Is training running?")
        return
    
    print("📊 Monitoring training progress...")
    print("Press Ctrl+C to stop monitoring\n")
    
    last_size = 0
    epoch_pattern = "Epoch "
    loss_pattern = "loss="
    val_pattern = "Val Loss:"
    
    try:
        while True:
            # Check log file
            if os.path.exists(log_file):
                current_size = os.path.getsize(log_file)
                
                if current_size > last_size:
                    # Read new content
                    with open(log_file, 'r') as f:
                        f.seek(last_size)
                        new_content = f.read()
                        
                        # Print relevant lines
                        lines = new_content.strip().split('\n')
                        for line in lines:
                            if any(pattern in line for pattern in [epoch_pattern, val_pattern, "INFO:", "ERROR:", "✅", "❌"]):
                                # Clean up the line for better readability
                                clean_line = line.strip()
                                if clean_line:
                                    timestamp = time.strftime("%H:%M:%S")
                                    print(f"[{timestamp}] {clean_line}")
                    
                    last_size = current_size
            
            # Check for model checkpoints
            if os.path.exists(models_dir):
                checkpoints = list(Path(models_dir).glob("*.pt"))
                if checkpoints:
                    latest_checkpoint = max(checkpoints, key=os.path.getctime)
                    mod_time = os.path.getmtime(latest_checkpoint)
                    time_diff = time.time() - mod_time
                    
                    if time_diff < 300:  # Less than 5 minutes old
                        print(f"💾 Latest checkpoint: {latest_checkpoint.name} ({time_diff:.0f}s ago)")
            
            # Check if training is still running
            if not is_training_running():
                print("\n🏁 Training process has finished.")
                break
            
            time.sleep(30)  # Check every 30 seconds
            
    except KeyboardInterrupt:
        print("\n⏹️  Monitoring stopped by user.")
    
    # Final summary
    print_training_summary()

def is_training_running():
    """Check if training process is still running."""
    try:
        import subprocess
        result = subprocess.run(['pgrep', '-f', 'train.py'], capture_output=True, text=True)
        return len(result.stdout.strip()) > 0
    except:
        return True  # Assume running if can't check

def print_training_summary():
    """Print a summary of training results."""
    print("\n📈 Training Summary")
    print("=" * 50)
    
    # Check for model files
    models_dir = Path("models")
    if models_dir.exists():
        checkpoints = list(models_dir.glob("*.pt"))
        if checkpoints:
            print(f"✅ Found {len(checkpoints)} model checkpoints")
            
            # Check for best model
            best_model = models_dir / "best_model.pt"
            if best_model.exists():
                size_mb = best_model.stat().st_size / (1024*1024)
                print(f"🏆 Best model saved: {size_mb:.1f} MB")
        
        # Check for vocabulary
        vocab_file = models_dir / "vocabulary.json"
        if vocab_file.exists():
            with open(vocab_file, 'r') as f:
                vocab_data = json.load(f)
                print(f"📚 Vocabulary: {vocab_data.get('vocab_size', 'unknown')} tokens")
    
    # Check for training plots
    plots = list(Path(".").glob("*training_history*"))
    if plots:
        print(f"📊 Training plots: {len(plots)} files")
    
    # Check for evaluation samples
    eval_dir = Path("evaluation_samples")
    if eval_dir.exists():
        midi_files = list(eval_dir.glob("*.mid"))
        audio_files = list(eval_dir.glob("*.wav"))
        print(f"🎵 Generated samples: {len(midi_files)} MIDI, {len(audio_files)} audio")
    
    print("\n🎉 Training monitoring complete!")

if __name__ == "__main__":
    monitor_training()
