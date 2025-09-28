"""
Configuration file for the Final OMR Vision Transformer project.
Optimized for PrIMuS dataset and real optical music recognition.
"""
import os
from dataclasses import dataclass
from typing import List, Tuple
import torch

@dataclass
class ModelConfig:
    """Configuration for the Vision Transformer model."""
    # Model architecture - optimized for OMR
    image_size: int = 256  # Increased for better sheet music detail
    patch_size: int = 16
    num_layers: int = 12
    hidden_size: int = 768
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    
    # Encoder-Decoder architecture
    encoder_layers: int = 8   # ViT encoder layers
    decoder_layers: int = 4   # Transformer decoder layers
    
    # Output configuration - will be updated based on PrIMuS vocabulary
    max_sequence_length: int = 1024  # Increased for complex music
    vocab_size: int = 2000  # Will be updated from dataset
    
    # Training optimization
    learning_rate: float = 1e-4  # Lower for stable training
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1  # Helps with generalization

@dataclass
class DataConfig:
    """Configuration for data processing."""
    # PrIMuS dataset paths
    primus_data_dir: str = "primusCalvoRizoAppliedSciences2018"
    data_dir: str = "data"
    output_dir: str = "outputs"
    model_save_dir: str = "models"
    
    # Image processing - optimized for sheet music
    image_size: Tuple[int, int] = (256, 256)  # Better resolution for music
    normalize_mean: List[float] = None  # Will use ImageNet defaults
    normalize_std: List[float] = None
    
    # Data loading
    batch_size: int = 8  # Reduced for CPU training stability
    num_workers: int = 0  # Disable multiprocessing for macOS compatibility
    pin_memory: bool = False  # Disable for CPU training
    
    # Data splits
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    def __post_init__(self):
        if self.normalize_mean is None:
            self.normalize_mean = [0.485, 0.456, 0.406]
        if self.normalize_std is None:
            self.normalize_std = [0.229, 0.224, 0.225]

@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Training parameters - optimized for CPU training
    num_epochs: int = 50  # Reduced for CPU training
    learning_rate: float = 5e-4  # Slightly higher for faster convergence
    weight_decay: float = 0.01
    warmup_steps: int = 500  # Reduced warmup
    max_grad_norm: float = 1.0
    save_every_n_epochs: int = 5  # Save more frequently
    validate_every_n_epochs: int = 1  # Validate every epoch
    log_every_n_steps: int = 20  # Log more frequently
    
    # Optimization
    optimizer: str = "adamw"
    scheduler: str = "cosine"  # Cosine annealing for better convergence
    
    # Hardware
    device: str = "cpu"  # Will be set to 'cuda' below if available
    mixed_precision: bool = False  # Disable for CPU training
    
    # Regularization
    dropout: float = 0.1
    label_smoothing: float = 0.1
    
    # Checkpointing
    save_best_model: bool = True
    early_stopping_patience: int = 10  # Reduced for CPU training
    
    # Logging
    use_wandb: bool = False  # Set to True if you want to use wandb
    project_name: str = "finale-omr-transformer"
    experiment_name: str = "primus-vit-baseline"
    
    # Model saving
    model_save_dir: str = "models"

@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    # OMR-specific metrics
    compute_symbol_accuracy: bool = True
    compute_sequence_accuracy: bool = True
    compute_edit_distance: bool = True
    compute_musical_metrics: bool = True
    
    # MIDI evaluation
    generate_midi_samples: bool = True
    generate_audio_samples: bool = True
    num_eval_samples: int = 10  # Number of samples to generate during validation

# Global configuration instances
model_config = ModelConfig()
data_config = DataConfig()
training_config = TrainingConfig()
evaluation_config = EvaluationConfig()

# Create necessary directories
os.makedirs(data_config.data_dir, exist_ok=True)
os.makedirs(data_config.output_dir, exist_ok=True)
os.makedirs(data_config.model_save_dir, exist_ok=True)
os.makedirs(training_config.model_save_dir, exist_ok=True)
# Prefer GPU if available
try:
    if torch.cuda.is_available():
        training_config.device = "cuda"
except Exception:
    pass

# Update paths to use absolute paths (robust to workspace layout)
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _contains_primus_packages(path: str) -> bool:
    try:
        return any(name.startswith("package_") for name in os.listdir(path))
    except Exception:
        return False

# Prefer environment override if provided
primus_env = os.environ.get("PRIMUS_DIR")
if primus_env and os.path.isdir(primus_env):
    data_config.primus_data_dir = primus_env
else:
    # Try sibling to project root (one level up from this file's parent)
    project_root = os.path.dirname(BASE_DIR)  # .../finale
    candidate1 = os.path.join(project_root, "primusCalvoRizoAppliedSciences2018")
    # Try workspace root (two levels up from this file)
    workspace_root = os.path.dirname(project_root)  # .../shivika
    candidate2 = os.path.join(workspace_root, "primusCalvoRizoAppliedSciences2018")
    # Handle nested folder case: .../primusCalvoRizoAppliedSciences2018/primusCalvoRizoAppliedSciences2018
    candidate3 = os.path.join(candidate1, "primusCalvoRizoAppliedSciences2018")
    candidate4 = os.path.join(candidate2, "primusCalvoRizoAppliedSciences2018")

    for path in (candidate1, candidate2, candidate3, candidate4):
        if os.path.isdir(path) and _contains_primus_packages(path):
            data_config.primus_data_dir = path
            break
    else:
        # Fallback to candidate2 even if empty; loader will log 0 samples
        data_config.primus_data_dir = candidate2

print(f"📁 Configuration loaded:")
print(f"   - Device: {training_config.device}")
print(f"   - PrIMuS data: {data_config.primus_data_dir}")
print(f"   - Image size: {data_config.image_size}")
print(f"   - Batch size: {data_config.batch_size}")
