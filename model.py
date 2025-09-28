"""
Enhanced Vision Transformer with Encoder-Decoder architecture for OMR.
Architecture: Sheet Music Image → ViT Encoder → Transformer Decoder → Semantic Tokens
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math
import logging

logger = logging.getLogger(__name__)

class PatchEmbedding(nn.Module):
    """Convert image patches to embeddings with improved handling for sheet music."""
    
    def __init__(self, img_size: int = 256, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Use convolutional layer for patch embedding
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # Layer normalization for stability
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        # x: (batch_size, channels, height, width)
        B, C, H, W = x.shape
        
        # Ensure input size is correct
        assert H == self.img_size and W == self.img_size, \
            f"Input image size ({H}x{W}) doesn't match model ({self.img_size}x{self.img_size})"
        
        # Convert to patches
        x = self.projection(x)  # (batch_size, embed_dim, n_patches^0.5, n_patches^0.5)
        x = x.flatten(2)  # (batch_size, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (batch_size, n_patches, embed_dim)
        
        # Apply normalization
        x = self.norm(x)
        
        return x

class MultiHeadAttention(nn.Module):
    """Multi-head attention with support for both self-attention and cross-attention."""
    
    def __init__(self, embed_dim: int = 768, num_heads: int = 12, dropout: float = 0.1, is_causal: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.is_causal = is_causal
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Separate projections for Q, K, V to support cross-attention
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_dropout = nn.Dropout(dropout)
        
        # Scale factor for attention
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x, encoder_features=None, mask=None):
        B, N, C = x.shape
        
        # Generate Q from input
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        if encoder_features is not None:
            # Cross-attention: K,V from encoder features
            k = self.k_proj(encoder_features).reshape(B, encoder_features.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(encoder_features).reshape(B, encoder_features.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        else:
            # Self-attention: K,V from input
            k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask if needed (for decoder)
        if self.is_causal:
            causal_mask = torch.triu(torch.ones(N, N, device=x.device), diagonal=1).bool()
            attn = attn.masked_fill(causal_mask, float('-inf'))
        
        # Apply custom mask if provided
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_dropout(x)
        
        return x

class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture."""
    
    def __init__(self, embed_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0, 
                 dropout: float = 0.1, is_causal: bool = False):
        super().__init__()
        
        # Pre-norm architecture (more stable)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout, is_causal)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_features = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, mask=None):
        # Pre-norm with residual connections
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x

class VisionEncoder(nn.Module):
    """Vision Transformer encoder for processing sheet music images."""
    
    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Learnable positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, is_causal=False)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Initialize positional embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        """
        Forward pass through vision encoder.
        
        Args:
            x: Input images (batch_size, channels, height, width)
            
        Returns:
            Encoded features (batch_size, num_patches, embed_dim)
        """
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final normalization
        x = self.norm(x)
        
        return x

class TransformerDecoder(nn.Module):
    """Transformer decoder for generating semantic token sequences."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        max_seq_len: int = 1024
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        
        # Positional embeddings for decoder
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        # Cross-attention projection for encoder features
        self.encoder_proj = nn.Linear(embed_dim, embed_dim)
        
        # Decoder blocks with causal attention
        self.blocks = nn.ModuleList([
            TransformerDecoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        
        # Final layer norm and output projection
        self.norm = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, vocab_size)
        
        # Initialize weights
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.token_embed.weight, std=0.02)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, encoder_features, target_tokens=None, max_length=None):
        """
        Forward pass through transformer decoder.
        
        Args:
            encoder_features: Encoded image features (batch_size, num_patches, embed_dim)
            target_tokens: Target token sequence for training (batch_size, seq_len)
            max_length: Maximum generation length for inference
            
        Returns:
            logits: Output logits (batch_size, seq_len, vocab_size)
        """
        # Project encoder features for cross-attention
        encoder_features = self.encoder_proj(encoder_features)
        
        if target_tokens is not None:
            # Training mode: use teacher forcing
            return self._forward_teacher_forcing(encoder_features, target_tokens)
        else:
            # Inference mode: autoregressive generation
            max_length = max_length or self.max_seq_len
            return self._forward_autoregressive(encoder_features, max_length)
    
    def _forward_teacher_forcing(self, encoder_features, target_tokens):
        """Forward pass with teacher forcing during training."""
        B, seq_len = target_tokens.shape
        
        # Token embeddings
        token_emb = self.token_embed(target_tokens)
        
        # Add positional embeddings
        pos_emb = self.pos_embed[:, :seq_len, :]
        x = token_emb + pos_emb
        x = self.pos_dropout(x)
        
        # Apply decoder blocks
        for block in self.blocks:
            x = block(x, encoder_features)
        
        # Final normalization and projection
        x = self.norm(x)
        logits = self.output_proj(x)
        
        return logits
    
    def _forward_autoregressive(self, encoder_features, max_length):
        """Forward pass with autoregressive generation during inference."""
        B = encoder_features.shape[0]
        device = encoder_features.device
        
        # Start with START token
        generated = torch.ones(B, 1, dtype=torch.long, device=device)  # <START> token = 1
        
        for _ in range(max_length - 1):
            # Get current sequence length
            seq_len = generated.shape[1]
            
            # Token embeddings for current sequence
            token_emb = self.token_embed(generated)
            pos_emb = self.pos_embed[:, :seq_len, :]
            x = token_emb + pos_emb
            x = self.pos_dropout(x)
            
            # Apply decoder blocks
            for block in self.blocks:
                x = block(x, encoder_features)
            
            # Get logits for next token
            x = self.norm(x)
            logits = self.output_proj(x)  # (B, seq_len, vocab_size)
            
            # Sample next token (greedy for now)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # (B, 1)
            
            # Append to sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop if all sequences have generated END token
            if (next_token == 2).all():  # <END> token = 2
                break
        
        return generated

class TransformerDecoderBlock(nn.Module):
    """Decoder block with self-attention and cross-attention."""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        
        # Self-attention (causal)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout, is_causal=True)
        
        # Cross-attention
        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, dropout, is_causal=False)
        
        # MLP
        self.norm3 = nn.LayerNorm(embed_dim)
        hidden_features = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, encoder_features):
        # Self-attention with causal mask
        x = x + self.self_attn(self.norm1(x))
        
        # Cross-attention with encoder features
        x = x + self.cross_attn(self.norm2(x), encoder_features=encoder_features)
        
        # MLP
        x = x + self.mlp(self.norm3(x))
        
        return x

class OMRTransformer(nn.Module):
    """Complete OMR model with Vision Encoder and Transformer Decoder."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Vision encoder
        self.vision_encoder = VisionEncoder(
            img_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.hidden_size,
            num_layers=config.encoder_layers,
            num_heads=config.num_attention_heads,
            dropout=config.hidden_dropout_prob
        )
        
        # Transformer decoder
        self.transformer_decoder = TransformerDecoder(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            num_layers=config.decoder_layers,
            num_heads=config.num_attention_heads,
            dropout=config.hidden_dropout_prob,
            max_seq_len=config.max_sequence_length
        )
        
        # Loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=0,  # Ignore padding tokens
            label_smoothing=getattr(config, 'label_smoothing', 0.0)
        )
    
    def forward(self, images, target_tokens=None):
        """
        Forward pass.
        
        Args:
            images: Input images (batch_size, channels, height, width)
            target_tokens: Target token sequences for training (batch_size, seq_len)
            
        Returns:
            If training: (logits, loss)
            If inference: generated_tokens
        """
        # Encode images
        encoder_features = self.vision_encoder(images)
        
        if target_tokens is not None:
            # Training mode
            # Use teacher forcing: input is target_tokens shifted right
            decoder_input = target_tokens[:, :-1]  # Remove last token
            decoder_target = target_tokens[:, 1:]   # Remove first token
            
            logits = self.transformer_decoder(encoder_features, decoder_input)
            
            # Compute loss
            loss = self.criterion(
                logits.contiguous().view(-1, logits.size(-1)),
                decoder_target.contiguous().view(-1)
            )
            
            return logits, loss
        else:
            # Inference mode
            generated_tokens = self.transformer_decoder(encoder_features)
            return generated_tokens
    
    def generate(self, images, max_length=None, temperature=1.0):
        """Generate semantic tokens from images."""
        self.eval()
        with torch.no_grad():
            generated_tokens = self.forward(images)
        return generated_tokens

def create_model(config):
    """Create and initialize the OMR model."""
    model = OMRTransformer(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Model created with {total_params:,} total parameters ({trainable_params:,} trainable)")
    
    return model

if __name__ == "__main__":
    # Test the model
    from config import model_config
    
    # Update config for testing
    model_config.vocab_size = 2000
    
    # Create model
    model = create_model(model_config)
    
    # Test input
    batch_size = 2
    images = torch.randn(batch_size, 3, 256, 256)
    target_tokens = torch.randint(0, 2000, (batch_size, 100))
    
    print(f"🎼 Model Architecture Test:")
    print(f"   - Input shape: {images.shape}")
    print(f"   - Target shape: {target_tokens.shape}")
    
    # Forward pass
    logits, loss = model(images, target_tokens)
    print(f"   - Output logits: {logits.shape}")
    print(f"   - Loss: {loss.item():.4f}")
    
    # Generate
    generated = model.generate(images, max_length=50)
    print(f"   - Generated shape: {generated.shape}")
    print(f"   - Generated tokens (first 10): {generated[0, :10].tolist()}")
    
    print(f"✅ Model test completed successfully!")
