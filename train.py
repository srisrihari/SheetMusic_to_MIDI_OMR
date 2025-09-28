"""
Training pipeline for the Final OMR Vision Transformer.
Implements the complete training loop with proper OMR evaluation metrics.
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import logging
from datetime import datetime
import json
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

from config import model_config, data_config, training_config, evaluation_config
from model import create_model
from data_preprocessing import create_data_loaders, save_vocabulary
from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer
from evaluation_metrics import OMREvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OMRTrainer:
    """Trainer class for the OMR Vision Transformer model."""
    
    def __init__(self, model, train_loader, val_loader, vocabulary, config):
        """
        Initialize trainer.
        
        Args:
            model: The model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            vocabulary: PrIMuS vocabulary object
            config: Training configuration
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocabulary = vocabulary
        self.config = config
        
        # Set up device
        self.device = torch.device(config.device)
        self.model.to(self.device)
        
        # Set up optimizer with different learning rates for encoder/decoder
        encoder_params = list(self.model.vision_encoder.parameters())
        decoder_params = list(self.model.transformer_decoder.parameters())
        
        self.optimizer = optim.AdamW([
            {'params': encoder_params, 'lr': config.learning_rate * 0.5},  # Lower LR for encoder
            {'params': decoder_params, 'lr': config.learning_rate}  # Higher LR for decoder
        ], weight_decay=config.weight_decay)
        
        # Set up scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
            eta_min=config.learning_rate * 0.01
        )
        
        # Set up mixed precision training
        if config.mixed_precision and torch.cuda.is_available():
            try:
                self.scaler = GradScaler('cuda')
            except:
                self.scaler = GradScaler()
        else:
            self.scaler = None
        
        # Set up evaluation tools
        self.midi_converter = SemanticToMIDIConverter()
        self.audio_synthesizer = AudioSynthesizer()
        self.evaluator = OMREvaluator(vocabulary)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        self.patience_counter = 0
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_symbol_accuracy': [],
            'val_sequence_accuracy': [],
            'learning_rate': []
        }
        
        # Create output directories
        os.makedirs(config.model_save_dir, exist_ok=True)
        os.makedirs("evaluation_samples", exist_ok=True)
        
        # Initialize wandb if enabled and available
        if config.use_wandb and WANDB_AVAILABLE:
            wandb.init(
                project=config.project_name,
                name=config.experiment_name,
                config=vars(config)
            )
            wandb.watch(self.model, log_freq=100)
        elif config.use_wandb and not WANDB_AVAILABLE:
            logger.warning("wandb requested but not available. Install with: pip install wandb")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.device)
            tokens = batch['tokens'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    logits, loss = self.model(images, tokens)
            else:
                logits, loss = self.model(images, tokens)
            
            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/(batch_idx+1):.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Log to wandb
            if self.config.use_wandb and WANDB_AVAILABLE and (batch_idx + 1) % self.config.log_every_n_steps == 0:
                wandb.log({
                    'train_loss': loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'epoch': self.current_epoch,
                    'step': self.current_epoch * num_batches + batch_idx
                })
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch with OMR-specific metrics."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch_idx, batch in enumerate(pbar):
                images = batch['image'].to(self.device)
                tokens = batch['tokens'].to(self.device)
                
                # Forward pass
                if self.scaler:
                    with autocast():
                        logits, loss = self.model(images, tokens)
                else:
                    logits, loss = self.model(images, tokens)
                
                total_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                targets = tokens[:, 1:]  # Remove START token
                
                # Store for evaluation
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Compute OMR metrics
        metrics = self.evaluator.compute_metrics(all_predictions, all_targets)
        
        # Generate sample outputs
        if evaluation_config.generate_midi_samples:
            self.generate_evaluation_samples()
        
        results = {
            'val_loss': avg_loss,
            'val_symbol_accuracy': metrics['symbol_accuracy'],
            'val_sequence_accuracy': metrics['sequence_accuracy'],
            'val_edit_distance': metrics['edit_distance']
        }
        
        return results
    
    def generate_evaluation_samples(self, num_samples: int = 5):
        """Generate sample MIDI and audio files for evaluation."""
        self.model.eval()
        
        # Take a few samples from validation set
        sample_batch = next(iter(self.val_loader))
        images = sample_batch['image'][:num_samples].to(self.device)
        
        with torch.no_grad():
            # Generate predictions
            generated_tokens = self.model.generate(images, max_length=512)
        
        # Convert to MIDI and audio
        for i in range(num_samples):
            try:
                # Convert token IDs to tokens
                token_ids = generated_tokens[i].cpu().numpy()
                tokens = []
                
                for token_id in token_ids:
                    token = self.vocabulary.id_to_token.get(token_id, '<UNK>')
                    if token == '<END>':
                        break
                    if token not in ['<PAD>', '<START>', '<UNK>']:
                        tokens.append(token)
                
                # Generate MIDI
                midi_path = f"evaluation_samples/epoch_{self.current_epoch}_sample_{i}.mid"
                midi = self.midi_converter.semantic_tokens_to_midi(tokens, midi_path)
                
                # Generate audio if requested
                if evaluation_config.generate_audio_samples:
                    audio_path = f"evaluation_samples/epoch_{self.current_epoch}_sample_{i}.wav"
                    self.audio_synthesizer.midi_to_audio(midi, audio_path)
                
                logger.info(f"Generated sample {i}: {len(tokens)} tokens → {len(midi.instruments[0].notes)} notes")
                
            except Exception as e:
                logger.warning(f"Error generating sample {i}: {e}")
    
    def save_checkpoint(self, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'vocab': self.vocabulary.token_to_id,
            'vocab_size': len(self.vocabulary),
            'config': vars(self.config),
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config.model_save_dir, f'checkpoint_epoch_{self.current_epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.config.model_save_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            logger.info(f"New best model saved with validation accuracy: {metrics.get('val_symbol_accuracy', 0):.4f}")
    
    def plot_training_history(self):
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.training_history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.training_history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plots
        axes[0, 1].plot(self.training_history['val_symbol_accuracy'], label='Symbol Accuracy')
        axes[0, 1].plot(self.training_history['val_sequence_accuracy'], label='Sequence Accuracy')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate
        axes[1, 0].plot(self.training_history['learning_rate'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].grid(True)
        
        # Remove empty subplot
        axes[1, 1].remove()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.model_save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def train(self):
        """Main training loop."""
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        logger.info(f"Model has {sum(p.numel() for p in self.model.parameters()):,} parameters")
        logger.info(f"Training on {len(self.train_loader)} batches, validating on {len(self.val_loader)} batches")
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            if epoch % self.config.validate_every_n_epochs == 0:
                val_metrics = self.validate_epoch()
                
                # Update training history
                self.training_history['train_loss'].append(train_metrics['train_loss'])
                self.training_history['val_loss'].append(val_metrics['val_loss'])
                self.training_history['val_symbol_accuracy'].append(val_metrics['val_symbol_accuracy'])
                self.training_history['val_sequence_accuracy'].append(val_metrics['val_sequence_accuracy'])
                self.training_history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
                
                # Check for best model
                current_accuracy = val_metrics['val_symbol_accuracy']
                is_best = current_accuracy > self.best_val_accuracy
                
                if is_best:
                    self.best_val_accuracy = current_accuracy
                    self.best_val_loss = val_metrics['val_loss']
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # Log metrics
                logger.info(f"Epoch {epoch}: Train Loss: {train_metrics['train_loss']:.4f}, "
                          f"Val Loss: {val_metrics['val_loss']:.4f}, "
                          f"Val Accuracy: {current_accuracy:.4f}")
                
                # Log to wandb
                if self.config.use_wandb and WANDB_AVAILABLE:
                    wandb.log({
                        **train_metrics,
                        **val_metrics,
                        'epoch': epoch,
                        'best_val_accuracy': self.best_val_accuracy
                    })
                
                # Save checkpoint
                if epoch % self.config.save_every_n_epochs == 0 or is_best:
                    self.save_checkpoint(val_metrics, is_best)
                
                # Early stopping
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break
            
            # Update learning rate
            self.scheduler.step()
            
            # Plot training history periodically
            if epoch % 20 == 0 and epoch > 0:
                self.plot_training_history()
        
        # Final checkpoint and plots
        if hasattr(self, 'val_metrics'):
            self.save_checkpoint(val_metrics)
        self.plot_training_history()
        
        logger.info("Training completed!")
        logger.info(f"Best validation accuracy: {self.best_val_accuracy:.4f}")

def main():
    """Main training function."""
    # Load data
    logger.info("Loading PrIMuS dataset...")
    train_loader, val_loader, test_loader, vocabulary = create_data_loaders(
        primus_dir=data_config.primus_data_dir,
        batch_size=data_config.batch_size,
        num_workers=data_config.num_workers,
        image_size=data_config.image_size,
        max_sequence_length=model_config.max_sequence_length
    )
    
    # Update model config with vocabulary size
    model_config.vocab_size = len(vocabulary)
    logger.info(f"Vocabulary size: {len(vocabulary)}")
    
    # Save vocabulary
    vocab_path = os.path.join(data_config.model_save_dir, 'vocabulary.json')
    save_vocabulary(vocabulary, vocab_path)
    
    # Create model
    logger.info("Creating model...")
    model = create_model(model_config)
    
    # Create trainer
    trainer = OMRTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocabulary=vocabulary,
        config=training_config
    )
    
    # Start training
    trainer.train()
    
    # Final evaluation on test set
    logger.info("Evaluating on test set...")
    # TODO: Implement test evaluation
    
    logger.info("Training pipeline completed successfully!")

if __name__ == "__main__":
    main()
