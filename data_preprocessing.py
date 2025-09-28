"""
Data preprocessing pipeline for PrIMuS dataset.
Handles the real OMR task: Sheet Music Images → Semantic Tokens
"""
import os
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import logging

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PrIMuSVocabulary:
    """Vocabulary manager for PrIMuS semantic tokens."""
    
    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self.special_tokens = {
            "<PAD>": 0,
            "<START>": 1, 
            "<END>": 2,
            "<UNK>": 3
        }
        
        # Initialize with special tokens
        self.token_to_id.update(self.special_tokens)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.next_id = len(self.special_tokens)
    
    def add_token(self, token: str) -> int:
        """Add a token to vocabulary if not exists."""
        if token not in self.token_to_id:
            self.token_to_id[token] = self.next_id
            self.id_to_token[self.next_id] = token
            self.next_id += 1
        return self.token_to_id[token]
    
    def get_token_id(self, token: str) -> int:
        """Get token ID, return UNK if not found."""
        return self.token_to_id.get(token, self.special_tokens["<UNK>"])
    
    def get_token(self, token_id: int) -> str:
        """Get token from ID."""
        return self.id_to_token.get(token_id, "<UNK>")
    
    def encode_sequence(self, tokens: List[str]) -> List[int]:
        """Encode token sequence to IDs."""
        return [self.get_token_id(token) for token in tokens]
    
    def decode_sequence(self, token_ids: List[int]) -> List[str]:
        """Decode ID sequence to tokens."""
        return [self.get_token(token_id) for token_id in token_ids]
    
    def __len__(self):
        return len(self.token_to_id)
    
    def save(self, path: str):
        """Save vocabulary to file."""
        vocab_data = {
            'token_to_id': self.token_to_id,
            'id_to_token': self.id_to_token,
            'vocab_size': len(self.token_to_id)
        }
        with open(path, 'w') as f:
            json.dump(vocab_data, f, indent=2)
        logger.info(f"Vocabulary saved to {path} (size: {len(self.token_to_id)})")
    
    @classmethod
    def load(cls, path: str):
        """Load vocabulary from file."""
        vocab = cls()
        with open(path, 'r') as f:
            vocab_data = json.load(f)
        
        vocab.token_to_id = vocab_data['token_to_id']
        vocab.id_to_token = {int(k): v for k, v in vocab_data['id_to_token'].items()}
        vocab.next_id = len(vocab.token_to_id)
        
        logger.info(f"Vocabulary loaded from {path} (size: {len(vocab.token_to_id)})")
        return vocab

class PrIMuSDataset(Dataset):
    """Dataset class for PrIMuS sheet music data."""
    
    def __init__(
        self, 
        data_samples: List[Dict[str, str]], 
        vocabulary: PrIMuSVocabulary,
        transform=None,
        max_sequence_length: int = 1024
    ):
        """
        Initialize dataset.
        
        Args:
            data_samples: List of sample dictionaries with paths
            vocabulary: PrIMuS vocabulary object
            transform: Image transformations
            max_sequence_length: Maximum sequence length for padding/truncation
        """
        self.data_samples = data_samples
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_sequence_length = max_sequence_length
        
        logger.info(f"Dataset initialized with {len(self.data_samples)} samples")
    
    def _parse_semantic_file(self, semantic_path: str) -> List[str]:
        """Parse PrIMuS semantic file into tokens."""
        try:
            with open(semantic_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # Split by tabs and remove empty tokens
            tokens = [token.strip() for token in content.split('\t') if token.strip()]
            return tokens
            
        except Exception as e:
            logger.warning(f"Error parsing semantic file {semantic_path}: {e}")
            return []
    
    def _encode_sequence(self, tokens: List[str]) -> List[int]:
        """Encode token sequence with start/end tokens and padding."""
        # Add start token
        encoded = [self.vocabulary.special_tokens["<START>"]]
        
        # Add content tokens
        for token in tokens:
            encoded.append(self.vocabulary.get_token_id(token))
        
        # Add end token
        encoded.append(self.vocabulary.special_tokens["<END>"])
        
        # Pad or truncate to max length
        if len(encoded) > self.max_sequence_length:
            encoded = encoded[:self.max_sequence_length]
            # Ensure end token is present
            encoded[-1] = self.vocabulary.special_tokens["<END>"]
        else:
            # Pad with PAD tokens
            pad_length = self.max_sequence_length - len(encoded)
            encoded.extend([self.vocabulary.special_tokens["<PAD>"]] * pad_length)
        
        return encoded
    
    def __len__(self):
        return len(self.data_samples)
    
    def __getitem__(self, idx):
        sample = self.data_samples[idx]
        
        try:
            # Load image
            image = Image.open(sample['image_path']).convert('RGB')
            
            # Always apply transform to ensure consistent size
            if self.transform:
                image = self.transform(image)
            else:
                # Fallback transform to ensure consistent size
                fallback_transform = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.ToTensor()
                ])
                image = fallback_transform(image)
            
            # Parse semantic tokens
            semantic_tokens = self._parse_semantic_file(sample['semantic_path'])
            encoded_sequence = self._encode_sequence(semantic_tokens)
            
            return {
                'image': image,
                'tokens': torch.tensor(encoded_sequence, dtype=torch.long),
                'image_path': sample['image_path'],
                'semantic_path': sample['semantic_path'],
                'midi_path': sample['midi_path'],
                'original_tokens': semantic_tokens,
                'sequence_length': len(semantic_tokens) + 2  # +2 for START/END
            }
            
        except Exception as e:
            logger.warning(f"Error loading sample {idx} ({sample.get('image_path', 'unknown')}): {e}")
            # Return a dummy sample in case of error with consistent dimensions
            dummy_image = torch.zeros(3, 256, 256)  # Always tensor format
            dummy_tokens = torch.zeros(self.max_sequence_length, dtype=torch.long)
            dummy_tokens[0] = self.vocabulary.special_tokens["<START>"]
            dummy_tokens[1] = self.vocabulary.special_tokens["<END>"]
            
            return {
                'image': dummy_image,
                'tokens': dummy_tokens,
                'image_path': sample.get('image_path', ''),
                'semantic_path': sample.get('semantic_path', ''),
                'midi_path': sample.get('midi_path', ''),
                'original_tokens': [],
                'sequence_length': 2
            }

def load_primus_data(primus_dir: str) -> Tuple[List[Dict[str, str]], PrIMuSVocabulary]:
    """
    Load PrIMuS dataset and build vocabulary.
    
    Args:
        primus_dir: Path to PrIMuS dataset directory
        
    Returns:
        Tuple of (data_samples, vocabulary)
    """
    logger.info(f"Loading PrIMuS data from {primus_dir}")
    
    data_samples = []
    vocabulary = PrIMuSVocabulary()
    
    # Find all package directories
    package_dirs = [d for d in Path(primus_dir).iterdir() if d.is_dir() and d.name.startswith('package_')]
    
    for package_dir in package_dirs:
        logger.info(f"Processing {package_dir.name}...")
        
        # Find all sample directories in this package
        sample_dirs = [d for d in package_dir.iterdir() if d.is_dir()]
        
        for sample_dir in sample_dirs:
            sample_name = sample_dir.name
            
            # Expected files
            image_path = sample_dir / f"{sample_name}.png"
            semantic_path = sample_dir / f"{sample_name}.semantic"
            midi_path = sample_dir / f"{sample_name}.mid"
            
            # Check if all files exist
            if image_path.exists() and semantic_path.exists() and midi_path.exists():
                data_samples.append({
                    'image_path': str(image_path),
                    'semantic_path': str(semantic_path),
                    'midi_path': str(midi_path),
                    'sample_name': sample_name
                })
                
                # Build vocabulary from semantic file
                try:
                    with open(semantic_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                    tokens = [token.strip() for token in content.split('\t') if token.strip()]
                    
                    for token in tokens:
                        vocabulary.add_token(token)
                        
                except Exception as e:
                    logger.warning(f"Error reading {semantic_path}: {e}")
            else:
                missing_files = []
                if not image_path.exists(): missing_files.append("image")
                if not semantic_path.exists(): missing_files.append("semantic") 
                if not midi_path.exists(): missing_files.append("midi")
                logger.warning(f"Missing files for {sample_name}: {missing_files}")
    
    logger.info(f"Loaded {len(data_samples)} samples")
    logger.info(f"Vocabulary size: {len(vocabulary)}")
    
    return data_samples, vocabulary

def create_data_splits(
    data_samples: List[Dict[str, str]], 
    train_ratio: float = 0.8, 
    val_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Split data into train, validation, and test sets."""
    
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # First split: separate test set
    train_val_data, test_data = train_test_split(
        data_samples, 
        test_size=1-train_ratio-val_ratio, 
        random_state=random_seed
    )
    
    # Second split: separate train and validation
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_data, val_data = train_test_split(
        train_val_data,
        test_size=val_ratio_adjusted,
        random_state=random_seed
    )
    
    logger.info(f"Data splits - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    return train_data, val_data, test_data

def get_transforms(split: str = "train", image_size: Tuple[int, int] = (256, 256)):
    """Get image transformations for the specified split."""
    
    if split == "train":
        return transforms.Compose([
            transforms.Resize(image_size),
            # OMR-specific augmentations
            transforms.RandomRotation(degrees=1),  # Small rotation for scanned documents
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Document variations
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02)),  # Small shifts
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def custom_collate_fn(batch):
    """Custom collate function to handle variable-length data."""
    # Separate the different fields
    images = torch.stack([item['image'] for item in batch])
    tokens = torch.stack([item['tokens'] for item in batch])
    image_paths = [item['image_path'] for item in batch]
    semantic_paths = [item['semantic_path'] for item in batch]
    midi_paths = [item['midi_path'] for item in batch]
    original_tokens = [item['original_tokens'] for item in batch]  # Keep as list
    sequence_lengths = torch.tensor([item['sequence_length'] for item in batch])
    
    return {
        'image': images,
        'tokens': tokens,
        'image_path': image_paths,
        'semantic_path': semantic_paths,
        'midi_path': midi_paths,
        'original_tokens': original_tokens,
        'sequence_length': sequence_lengths
    }

def create_data_loaders(
    primus_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (256, 256),
    max_sequence_length: int = 1024
) -> Tuple[DataLoader, DataLoader, DataLoader, PrIMuSVocabulary]:
    """Create data loaders for train, validation, and test sets."""
    
    # Load PrIMuS data and build vocabulary
    data_samples, vocabulary = load_primus_data(primus_dir)
    
    # Create data splits
    train_samples, val_samples, test_samples = create_data_splits(data_samples)
    
    # Create datasets
    train_dataset = PrIMuSDataset(
        train_samples,
        vocabulary,
        transform=get_transforms("train", image_size),
        max_sequence_length=max_sequence_length
    )
    
    val_dataset = PrIMuSDataset(
        val_samples,
        vocabulary,
        transform=get_transforms("val", image_size),
        max_sequence_length=max_sequence_length
    )
    
    test_dataset = PrIMuSDataset(
        test_samples,
        vocabulary,
        transform=get_transforms("test", image_size),
        max_sequence_length=max_sequence_length
    )
    
    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    return train_loader, val_loader, test_loader, vocabulary

def save_vocabulary(vocabulary: PrIMuSVocabulary, save_path: str):
    """Save vocabulary to file."""
    vocabulary.save(save_path)

def load_vocabulary(vocab_path: str) -> PrIMuSVocabulary:
    """Load vocabulary from file."""
    return PrIMuSVocabulary.load(vocab_path)

if __name__ == "__main__":
    # Test the data loading
    from config import data_config
    
    train_loader, val_loader, test_loader, vocab = create_data_loaders(
        primus_dir=data_config.primus_data_dir,
        batch_size=data_config.batch_size,
        image_size=data_config.image_size
    )
    
    print(f"🎵 PrIMuS Data Loading Test:")
    print(f"   - Train batches: {len(train_loader)}")
    print(f"   - Val batches: {len(val_loader)}")
    print(f"   - Test batches: {len(test_loader)}")
    print(f"   - Vocabulary size: {len(vocab)}")
    
    # Test a sample batch
    for batch in train_loader:
        print(f"   - Image shape: {batch['image'].shape}")
        print(f"   - Tokens shape: {batch['tokens'].shape}")
        print(f"   - Sample tokens: {batch['original_tokens'][0][:5]}")  # First 5 tokens
        break
    
    # Save vocabulary
    vocab.save("primus_vocabulary.json")
    print(f"   - Vocabulary saved to primus_vocabulary.json")
