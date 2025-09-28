"""
Inference script for the Final OMR Vision Transformer.
Handles the complete pipeline: Image → ViT → Semantic Tokens → MIDI → Audio
"""
import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import argparse
import logging
from typing import Optional, Tuple, List, Dict, Any
import json
from datetime import datetime
from pathlib import Path

from config import model_config, data_config
from model import create_model
from data_preprocessing import PrIMuSVocabulary, get_transforms
from semantic_to_midi import SemanticToMIDIConverter, AudioSynthesizer
from evaluation_metrics import OMREvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OMRInference:
    """Inference class for the Final OMR model."""
    
    def __init__(self, model_path: str, vocab_path: Optional[str] = None):
        """
        Initialize inference.
        
        Args:
            model_path: Path to the trained model checkpoint
            vocab_path: Path to vocabulary file (optional, will try to load from checkpoint)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load model and vocabulary
        self.model, self.vocabulary = self._load_model_and_vocab(model_path, vocab_path)
        
        # Initialize conversion tools
        self.midi_converter = SemanticToMIDIConverter()
        self.audio_synthesizer = AudioSynthesizer()
        self.evaluator = OMREvaluator(self.vocabulary)
        
        # Image preprocessing
        self.transform = get_transforms("test", data_config.image_size)
        
        # Create output directory
        self.output_dir = "inference_outputs"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _load_model_and_vocab(self, model_path: str, vocab_path: Optional[str] = None):
        """Load model and vocabulary from checkpoint."""
        logger.info(f"Loading model from {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get vocabulary
        if 'vocab' in checkpoint:
            vocab_dict = checkpoint['vocab']
            vocabulary = PrIMuSVocabulary()
            vocabulary.token_to_id = vocab_dict
            vocabulary.id_to_token = {int(v): k for k, v in vocab_dict.items()}
            vocabulary.next_id = len(vocab_dict)
        elif vocab_path and os.path.exists(vocab_path):
            vocabulary = PrIMuSVocabulary.load(vocab_path)
        else:
            raise ValueError("Vocabulary not found in checkpoint or vocab_path")
        
        # Update model config
        model_config.vocab_size = len(vocabulary)
        if 'config' in checkpoint:
            # Update config from checkpoint if available
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                if hasattr(model_config, key):
                    setattr(model_config, key, value)
        
        # Create and load model
        model = create_model(model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        logger.info(f"Model loaded successfully. Vocabulary size: {len(vocabulary)}")
        
        return model, vocabulary
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess image for inference."""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            image_tensor = self.transform(image)
            
            # Add batch dimension
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            return image_tensor
            
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {e}")
            raise
    
    def generate_tokens(self, image: torch.Tensor, max_length: int = 1024) -> torch.Tensor:
        """Generate semantic tokens from image."""
        try:
            with torch.no_grad():
                generated_tokens = self.model.generate(image, max_length=max_length)
            
            return generated_tokens
            
        except Exception as e:
            logger.error(f"Error generating tokens: {e}")
            raise
    
    def tokens_to_semantic_sequence(self, tokens: torch.Tensor) -> List[str]:
        """Convert token tensor to semantic sequence."""
        try:
            # Convert to list
            if tokens.dim() > 1:
                tokens = tokens[0]  # Take first sample from batch
            
            token_ids = tokens.cpu().numpy().tolist()
            
            # Convert to semantic tokens
            semantic_tokens = []
            for token_id in token_ids:
                token = self.vocabulary.id_to_token.get(token_id, '<UNK>')
                
                # Stop at end token
                if token == '<END>':
                    break
                
                # Skip special tokens
                if token not in ['<PAD>', '<START>', '<UNK>']:
                    semantic_tokens.append(token)
            
            return semantic_tokens
            
        except Exception as e:
            logger.error(f"Error converting tokens to semantic sequence: {e}")
            return []
    
    def process_image(
        self,
        image_path: str,
        output_prefix: Optional[str] = None,
        save_midi: bool = True,
        save_audio: bool = True
    ) -> Dict[str, Any]:
        """
        Process a single image through the complete OMR pipeline.
        
        Args:
            image_path: Path to input image
            output_prefix: Prefix for output files (auto-generated if None)
            save_midi: Whether to save MIDI file
            save_audio: Whether to save audio file
            
        Returns:
            Dictionary with results and file paths
        """
        try:
            # Generate output prefix if not provided
            if output_prefix is None:
                image_name = Path(image_path).stem
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_prefix = f"{image_name}_{timestamp}"
            
            logger.info(f"Processing image: {image_path}")
            
            # Step 1: Preprocess image
            image_tensor = self.preprocess_image(image_path)
            
            # Step 2: Generate semantic tokens
            token_tensor = self.generate_tokens(image_tensor)
            semantic_tokens = self.tokens_to_semantic_sequence(token_tensor)
            
            logger.info(f"Generated {len(semantic_tokens)} semantic tokens")
            
            # Step 3: Convert to MIDI
            midi_file = None
            audio_file = None
            
            if save_midi and semantic_tokens:
                midi_file = os.path.join(self.output_dir, f"{output_prefix}.mid")
                midi = self.midi_converter.semantic_tokens_to_midi(semantic_tokens, midi_file)
                logger.info(f"MIDI saved: {midi_file}")
                
                # Step 4: Convert to audio
                if save_audio:
                    audio_file = os.path.join(self.output_dir, f"{output_prefix}.wav")
                    self.audio_synthesizer.midi_to_audio(midi, audio_file)
                    logger.info(f"Audio saved: {audio_file}")
            
            # Step 5: Save semantic tokens
            semantic_file = os.path.join(self.output_dir, f"{output_prefix}.semantic")
            with open(semantic_file, 'w') as f:
                f.write('\t'.join(semantic_tokens))
            
            # Step 6: Create result summary
            result = {
                'success': True,
                'image_path': image_path,
                'semantic_tokens': semantic_tokens,
                'num_tokens': len(semantic_tokens),
                'semantic_file': semantic_file,
                'midi_file': midi_file,
                'audio_file': audio_file,
                'num_notes': len(midi.instruments[0].notes) if midi_file and midi.instruments else 0,
                'processing_time': None  # Could add timing if needed
            }
            
            logger.info(f"Processing completed successfully: {len(semantic_tokens)} tokens → "
                       f"{result['num_notes']} notes")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return {
                'success': False,
                'image_path': image_path,
                'error': str(e),
                'semantic_tokens': [],
                'num_tokens': 0,
                'semantic_file': None,
                'midi_file': None,
                'audio_file': None,
                'num_notes': 0
            }
    
    def process_directory(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        image_extensions: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Output directory (uses self.output_dir if None)
            image_extensions: List of image extensions to process
            
        Returns:
            List of result dictionaries
        """
        if image_extensions is None:
            image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        
        if output_dir:
            self.output_dir = output_dir
            os.makedirs(self.output_dir, exist_ok=True)
        
        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(input_dir).glob(f"*{ext}"))
            image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(image_files)} images to process")
        
        results = []
        for i, image_path in enumerate(image_files):
            logger.info(f"Processing image {i+1}/{len(image_files)}: {image_path.name}")
            
            result = self.process_image(str(image_path))
            results.append(result)
            
            # Log progress
            if (i + 1) % 10 == 0:
                successful = sum(1 for r in results if r['success'])
                logger.info(f"Progress: {i+1}/{len(image_files)} processed, "
                           f"{successful} successful")
        
        # Summary
        successful = sum(1 for r in results if r['success'])
        total_tokens = sum(r['num_tokens'] for r in results if r['success'])
        total_notes = sum(r['num_notes'] for r in results if r['success'])
        
        logger.info(f"Batch processing completed:")
        logger.info(f"  - Total images: {len(results)}")
        logger.info(f"  - Successful: {successful}")
        logger.info(f"  - Total tokens generated: {total_tokens}")
        logger.info(f"  - Total notes generated: {total_notes}")
        
        return results
    
    def evaluate_on_ground_truth(
        self,
        image_dir: str,
        semantic_dir: str,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Evaluate model performance on ground truth data.
        
        Args:
            image_dir: Directory containing images
            semantic_dir: Directory containing ground truth semantic files
            num_samples: Number of samples to evaluate (None for all)
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Find matching image-semantic pairs
        image_files = list(Path(image_dir).glob("*.png"))
        
        predictions = []
        targets = []
        
        count = 0
        for image_file in image_files:
            if num_samples and count >= num_samples:
                break
            
            # Find corresponding semantic file
            semantic_file = Path(semantic_dir) / f"{image_file.stem}.semantic"
            
            if semantic_file.exists():
                try:
                    # Get model prediction
                    image_tensor = self.preprocess_image(str(image_file))
                    token_tensor = self.generate_tokens(image_tensor)
                    pred_tokens = self.tokens_to_semantic_sequence(token_tensor)
                    
                    # Get ground truth
                    with open(semantic_file, 'r') as f:
                        gt_content = f.read().strip()
                    gt_tokens = [token.strip() for token in gt_content.split('\t') if token.strip()]
                    
                    # Convert to token IDs for evaluation
                    pred_ids = self.vocabulary.encode_sequence(pred_tokens)
                    gt_ids = self.vocabulary.encode_sequence(gt_tokens)
                    
                    predictions.append(pred_ids)
                    targets.append(gt_ids)
                    
                    count += 1
                    
                    if count % 10 == 0:
                        logger.info(f"Evaluated {count} samples...")
                        
                except Exception as e:
                    logger.warning(f"Error evaluating {image_file}: {e}")
                    continue
        
        if not predictions:
            logger.error("No valid predictions generated for evaluation")
            return {}
        
        # Compute metrics
        logger.info(f"Computing metrics on {len(predictions)} samples...")
        metrics = self.evaluator.compute_metrics(predictions, targets)
        
        # Print detailed report
        self.evaluator.print_detailed_report(predictions, targets)
        
        return metrics

def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='OMR Vision Transformer Inference')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--image_path', type=str,
                       help='Path to input image or directory')
    parser.add_argument('--vocab_path', type=str,
                       help='Path to vocabulary file (optional)')
    parser.add_argument('--output_dir', type=str, default='inference_outputs',
                       help='Output directory for results')
    parser.add_argument('--batch', action='store_true',
                       help='Process directory of images')
    parser.add_argument('--no_midi', action='store_true',
                       help='Skip MIDI generation')
    parser.add_argument('--no_audio', action='store_true',
                       help='Skip audio generation')
    parser.add_argument('--evaluate', action='store_true',
                       help='Evaluate on ground truth (requires semantic files)')
    parser.add_argument('--semantic_dir', type=str,
                       help='Directory with ground truth semantic files (for evaluation)')
    
    args = parser.parse_args()
    
    # Initialize inference
    try:
        inference = OMRInference(args.model_path, args.vocab_path)
        inference.output_dir = args.output_dir
    except Exception as e:
        logger.error(f"Failed to initialize inference: {e}")
        return
    
    # Process images
    if args.evaluate and args.semantic_dir:
        # Evaluation mode
        if not args.image_path:
            logger.error("Image path required for evaluation")
            return
        
        logger.info("Running evaluation on ground truth data...")
        metrics = inference.evaluate_on_ground_truth(
            args.image_path, 
            args.semantic_dir,
            num_samples=100  # Limit for faster evaluation
        )
        
        print(f"\n📊 EVALUATION RESULTS:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
    
    elif args.batch:
        # Batch processing mode
        if not args.image_path:
            logger.error("Directory path required for batch processing")
            return
        
        logger.info(f"Processing all images in directory: {args.image_path}")
        results = inference.process_directory(args.image_path)
        
        # Save batch results
        results_file = os.path.join(args.output_dir, 'batch_results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Batch results saved to: {results_file}")
    
    else:
        # Single image processing
        if not args.image_path:
            logger.error("Image path required")
            return
        
        logger.info(f"Processing single image: {args.image_path}")
        result = inference.process_image(
            args.image_path,
            save_midi=not args.no_midi,
            save_audio=not args.no_audio
        )
        
        if result['success']:
            print(f"\n🎼 PROCESSING RESULTS:")
            print(f"   Image: {result['image_path']}")
            print(f"   Semantic tokens: {result['num_tokens']}")
            print(f"   Generated notes: {result['num_notes']}")
            print(f"   Semantic file: {result['semantic_file']}")
            if result['midi_file']:
                print(f"   MIDI file: {result['midi_file']}")
            if result['audio_file']:
                print(f"   Audio file: {result['audio_file']}")
            
            # Show first few tokens
            if result['semantic_tokens']:
                print(f"   First tokens: {' '.join(result['semantic_tokens'][:10])}")
        else:
            print(f"❌ Processing failed: {result['error']}")

if __name__ == "__main__":
    main()
