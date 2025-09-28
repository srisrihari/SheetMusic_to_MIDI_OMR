# Complete Deep-Dive: Sheet Music to MIDI Project Journey

## Table of Contents
1. [Assignment Context & Strategy](#1-assignment-context--strategy)
2. [Phase 1: Data Generation Experiments](#2-phase-1-data-generation-experiments)
3. [Phase 2: BYVoid Pipeline Stabilization](#3-phase-2-byvoid-pipeline-stabilization)
4. [Phase 3: Multi-Page Continuity Solutions](#4-phase-3-multi-page-continuity-solutions)
5. [Phase 4: Keras SMT Training](#5-phase-4-keras-smt-training)
6. [Phase 5: Final PrIMuS PyTorch Solution](#6-phase-5-final-primus-pytorch-solution)
7. [Technical Deep-Dives](#7-technical-deep-dives)
8. [Lessons Learned & Engineering Insights](#8-lessons-learned--engineering-insights)

---

## 1. Assignment Context & Strategy

### Objective
- **Primary Goal**: Build a CV system that takes sheet music images → produces MIDI + playable audio
- **Required Model**: Vision Transformer (specified preference)
- **Engineering Focus**: Emphasis on data handling, consistency, and reproducible pipelines
- **Constraints**: Headless operation, modest compute, clear documentation

### Strategic Approach
You chose a **multi-phase iterative approach**:
1. **Data Generation First**: Since OMR datasets are limited, create your own via MIDI→sheet rendering
2. **Rendering Stability**: Ensure consistent, high-quality sheet music generation
3. **Continuity Handling**: Solve multi-page musical continuity without losing context
4. **Model Experimentation**: Try different architectures (Keras vs PyTorch, different tokenizations)
5. **Real Dataset Migration**: Eventually move to established OMR dataset (PrIMuS) for validation

---

## 2. Phase 1: Data Generation Experiments

### Initial Approach: music21 + MuseScore
**Files**: `midi_to_sheet_clean.ipynb`, early experiments

**Strategy**: MIDI → MusicXML → MuseScore CLI → PNG images

```python
# Attempted workflow:
midi_file → music21.converter.parse() → score.write('musicxml') → 
musescore3 --headless score.xml -o output.png
```

**Technical Implementation**:
- Used `music21` to parse MIDI and convert to MusicXML
- Called MuseScore CLI in headless mode for professional rendering
- Target: 2048×3072 high-resolution grayscale images

**Critical Problems Encountered**:
1. **Percussion Stream Errors**: 
   ```python
   # Error: "Unpitched" instruments caused music21 parsing failures
   # Root cause: Drum tracks don't map cleanly to pitched notation
   ```

2. **MuseScore CLI Inconsistencies**:
   ```bash
   # Different versions had different flags
   musescore3 --headless  # vs musescore --no-gui
   # Qt dependency issues in headless environments
   # Blank page outputs on certain MIDI files
   ```

3. **Clef and Instrument Mapping**:
   ```python
   # music21 struggled with:
   # - Automatic clef selection for wide pitch ranges
   # - Multi-channel MIDI → multi-staff score conversion
   # - Time signature inheritance across tracks
   ```

**Why This Failed**: Too many moving parts (music21 + MuseScore + XML + Qt) created fragile dependencies.

### Learning: Need Simpler, More Direct Approach

---

## 3. Phase 2: BYVoid Pipeline Stabilization

### The BYVoid Solution
**Files**: `midi_to_sheet_byvoid_clean.ipynb`, `midi_to_sheet_byvoid_fresh.ipynb`

**Strategy**: Direct MIDI → PNG using BYVoid's MidiToSheetMusic tool

```bash
# Simple, robust command:
mono sheet.exe input.midi output_prefix
# Produces: output_prefix_1.png, output_prefix_2.png, etc.
```

**Technical Implementation**:

```python
def render_byvoid(midi_path: Path, out_dir: Path) -> List[Path]:
    """Render MIDI to sheet music pages using BYVoid."""
    base = safe_stem(midi_path)
    prefix = out_dir / base
    cmd = ["mono", str(BYVOID_EXE), str(midi_path), str(prefix)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print("BYVoid error:", midi_path.name, result.stderr.strip())
        return []
    
    # Find generated pages
    pages = sorted(out_dir.glob(f"{base}_*.png"))
    if not pages:
        # Check for single-page output
        single = out_dir / f"{base}.png"
        if single.exists():
            pages = [single]
    
    return pages
```

**Image Processing Pipeline**:
```python
def resize_and_pad(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize preserving aspect ratio, pad to exact dimensions."""
    im = im.convert("L")  # Grayscale
    scale = min(target_w / im.width, target_h / im.height)
    new_w = max(1, int(im.width * scale))
    new_h = max(1, int(im.height * scale))
    
    im_resized = im.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("L", (target_w, target_h), 255)  # White background
    canvas.paste(im_resized, ((target_w - new_w)//2, (target_h - new_h)//2))
    return canvas
```

**Data Organization**:
```python
# Standardized naming: sm_000001, sm_000002, etc.
def process_dataset():
    for idx, midi_file in enumerate(tqdm(midi_files), start=1):
        short_id = f"sm_{idx:06d}"
        pages = render_byvoid(midi_file, temp_dir)
        
        for page_num, page_path in enumerate(pages, start=1):
            # Process and save
            final_img = resize_and_pad(page_img, TARGET_WIDTH, TARGET_HEIGHT)
            page_id = f"{short_id}_page_{page_num:02d}"
            output_path = OUTPUT_IMAGES_DIR / f"{page_id}.png"
            final_img.save(output_path)
            
            # Add to index
            csv_row = [page_id, str(output_path), str(midi_output), 
                      page_num, len(pages), TARGET_WIDTH, TARGET_HEIGHT]
```

**Why This Worked**:
- **Single Dependency**: Only needs Mono + BYVoid executable
- **Robust Rendering**: Handles percussion, complex scores without errors
- **Consistent Output**: Always produces clean, readable sheet music
- **Predictable Naming**: Easy to match images with MIDI sources

---

## 4. Phase 3: Multi-Page Continuity Solutions

### The Musical Continuity Problem
**Challenge**: Musical phrases often span multiple pages. Training on individual pages loses context.

### Solution A: Overlapping Sequence Images
**Files**: `midi_to_sheet_sequences.ipynb`, `smt_pipeline_2004.ipynb`

**Strategy**: Create training images by vertically concatenating consecutive pages

```python
def concat_vertical(images: List[Image.Image]) -> Image.Image:
    """Stack images vertically to preserve musical flow."""
    total_width = max(img.width for img in images)
    total_height = sum(img.height for img in images)
    
    canvas = Image.new("L", (total_width, total_height), 255)
    y_offset = 0
    for img in images:
        canvas.paste(img, (0, y_offset))
        y_offset += img.height
    
    return canvas

def build_sequences(k: int, output_dir: Path, output_csv: Path):
    """Build k-page overlapping sequences."""
    for base_id, group in df.groupby('base_id'):
        group = group.sort_values('page_num')
        page_paths = group['image_path'].tolist()
        
        # Create overlapping windows
        for i in range(len(page_paths) - k + 1):
            sequence_pages = [Image.open(p) for p in page_paths[i:i+k]]
            stacked = concat_vertical(sequence_pages)
            stacked = resize_and_pad(stacked, TARGET_W, TARGET_H)
            
            sequence_name = f"{base_id}_seq{k}_{i+1:02d}.png"
            output_path = output_dir / sequence_name
            stacked.save(output_path)
```

**Data Products**:
- `dataset/sequences_2/`: 2-page concatenated images
- `dataset/sequences_3/`: 3-page concatenated images
- Corresponding index CSVs with sequence metadata

### Solution B: Page-Aligned MIDI Splitting (Attempted)
**Files**: `midi_to_sheet_byvoid_clean.ipynb` (later sections)

**Strategy**: Split MIDI files to match individual pages using measure detection

```python
def count_measures_in_image(img_path: Path) -> int:
    """Estimate measures per page using CV barline detection."""
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Detect vertical lines (barlines)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel)
    
    # Count vertical line segments
    col_sums = vertical_lines.sum(axis=0)
    # ... peak detection logic ...
    return estimated_measures

def split_midi_by_measures(midi_path: Path, measures_per_page: List[int]) -> List[Path]:
    """Split MIDI using music21 measure extraction."""
    score = music21.converter.parse(str(midi_path))
    
    for i, measure_count in enumerate(measures_per_page):
        start_measure = sum(measures_per_page[:i]) + 1
        end_measure = start_measure + measure_count - 1
        
        # Extract measures preserving multi-staff structure
        page_score = music21.stream.Score()
        for part in score.parts:
            part_slice = part.measures(start_measure, end_measure)
            page_score.append(part_slice)
        
        output_path = f"{base}_page_{i+1:02d}.mid"
        page_score.write('midi', fp=output_path)
```

**Why This Was Abandoned**:
- **Measure Detection Unreliable**: CV-based barline counting was inconsistent across different score layouts
- **Music21 Complexity**: `measures()` method had edge cases with multi-staff scores
- **Context Loss**: Splitting lost important musical context like key changes, dynamics
- **Engineering Overhead**: Too complex for the core OMR task

**Decision**: Stick with sequence concatenation approach for continuity

---

## 5. Phase 4: Keras SMT Training

### SMT (Sheet Music Transformer) Architecture
**Files**: `smt_keras.ipynb`, `train_vit_seq2_keras.ipynb`, `smt_pipeline_2004.ipynb`

**Strategy**: End-to-end image → token sequence generation using Keras/TensorFlow

### Architecture Details

**Vision Encoder (ViT-style)**:
```python
def vit_encoder(inputs, dim=256, heads=8, blocks=6, patch_size=16):
    # Extract patches
    patches = tf.image.extract_patches(inputs,
                                       sizes=[1, patch_size, patch_size, 1],
                                       strides=[1, patch_size, patch_size, 1],
                                       rates=[1, 1, 1, 1],
                                       padding='VALID')
    
    num_patches = (IM_H // patch_size) * (IM_W // patch_size)
    x = layers.Reshape((num_patches, patches.shape[-1]))(patches)
    x = layers.Dense(dim)(x)  # Linear projection
    
    # Add positional embeddings
    pos = layers.Embedding(num_patches, dim)(tf.range(num_patches))
    x = x + pos
    
    # Transformer blocks
    for _ in range(blocks):
        y = layers.MultiHeadAttention(num_heads=heads, key_dim=dim)(x, x)
        x = layers.LayerNormalization()(x + y)
        
        y = layers.Dense(dim * 4, activation=tf.nn.gelu)(x)
        y = layers.Dense(dim)(y)
        x = layers.LayerNormalization()(x + y)
    
    # Use first token as sequence representation
    cls = layers.Lambda(lambda t: t[:,0:1,:])(x)
    return cls
```

**Transformer Decoder**:
```python
def transformer_decoder(memory, target_input, vocab_size, dim=256):
    # Token + positional embeddings
    pos = layers.Embedding(MAX_LEN, dim)(tf.range(MAX_LEN))
    y = layers.Embedding(vocab_size, dim)(target_input) + pos
    
    # Causal mask for autoregressive generation
    causal_mask = tf.linalg.band_part(tf.ones((MAX_LEN, MAX_LEN)), -1, 0)
    
    for _ in range(6):  # 6 decoder layers
        # Self-attention with causal masking
        y2 = layers.MultiHeadAttention(num_heads=8, key_dim=dim)(
            y, y, attention_mask=causal_mask)
        y = layers.LayerNormalization()(y + y2)
        
        # Cross-attention to encoder memory
        y2 = layers.MultiHeadAttention(num_heads=8, key_dim=dim)(y, memory)
        y = layers.LayerNormalization()(y + y2)
        
        # MLP
        y2 = layers.Dense(1024, activation=tf.nn.gelu)(y)
        y2 = layers.Dense(dim)(y2)
        y = layers.LayerNormalization()(y + y2)
    
    logits = layers.Dense(vocab_size)(y)
    return logits
```

### Training Strategy

**Data Pipeline (tf.data)**:
```python
def load_row(row):
    # Load and preprocess image
    img = Image.open(row['sequence_path']).convert('L')
    img = img.resize((IM_W, IM_H), Image.LANCZOS)
    x = np.array(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, -1)  # Add channel dimension
    
    # Load and pad tokens
    token_path = TOKENS_DIR / (Path(row['midi_path']).stem + '.json')
    token_data = json.loads(token_path.read_text())
    ids = token_data['ids'][:MAX_LEN]
    
    if len(ids) < MAX_LEN:
        ids += [0] * (MAX_LEN - len(ids))  # Pad with zeros
    
    return x, np.array(ids, np.int32)

# Create tf.data pipeline
def make_dataset(dataframe):
    rows = dataframe.to_dict('records')
    def generator():
        for row in rows:
            yield load_row(row)
    
    return tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec((IM_H, IM_W, 1), tf.float32),
            tf.TensorSpec((MAX_LEN,), tf.int32)
        )
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
```

**Loss Function (Teacher Forcing)**:
```python
class TeacherForcingLoss(keras.losses.Loss):
    def call(self, y_true, y_pred):
        # Shift for teacher forcing: predict next token
        y_true_shifted = y_true[:, 1:]  # Remove first token
        y_pred_shifted = y_pred[:, :-1]  # Remove last prediction
        
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            y_true_shifted, y_pred_shifted, from_logits=True
        )
        return tf.reduce_mean(loss)
```

### Tokenization Strategy

**MidiTok REMI Integration**:
```python
# NumPy compatibility shim for older libraries
import numpy as np
if not hasattr(np, 'int'):
    np.int = int

from miditok import REMI
import miditoolkit as mtk

tokenizer = REMI()

def tokenize_midi(midi_path: Path) -> List[int]:
    try:
        # Try modern API
        tokens = tokenizer.encode(str(midi_path))
    except Exception:
        # Fallback for older versions
        midi = mtk.MidiFile(str(midi_path))
        tokens = tokenizer.encode(midi) if hasattr(tokenizer, 'encode') else tokenizer.midi_to_tokens(midi)
    
    # Extract token IDs
    ids = tokens.ids if hasattr(tokens, 'ids') else tokens[0].ids
    return ids
```

**Why REMI**: 
- **Comprehensive**: Captures notes, durations, velocities, instruments
- **Sequential**: Natural fit for transformer decoders
- **Established**: Well-tested tokenization scheme

---

## 6. Phase 5: Final PrIMuS PyTorch Solution

### Migration to Real OMR Dataset

**Why Switch to PrIMuS**:
- **Ground Truth**: Real semantic annotations from human experts
- **OMR Standard**: Established dataset for OMR research
- **Simpler Tokens**: Musical semantics without MIDI complexity
- **Evaluation**: Standard OMR metrics available

### PrIMuS Data Format
```
# Each sample folder contains:
<sample_id>/
├── <sample_id>.png        # Sheet music image
├── <sample_id>.semantic   # Tab-delimited semantic tokens
└── <sample_id>.mid        # Reference MIDI

# Example semantic content:
clef-G2	keySignature-CM	timeSignature-4/4	note-C4_quarter	note-D4_quarter	barline
```

### PyTorch Architecture Deep-Dive

**Patch Embedding (model.py)**:
```python
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=256, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2  # 256 patches for 256×256 image
        
        # Convolutional patch projection
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size  # Non-overlapping patches
        )
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        # x: (B, 3, 256, 256)
        x = self.projection(x)  # (B, 768, 16, 16)
        x = x.flatten(2)        # (B, 768, 256)
        x = x.transpose(1, 2)   # (B, 256, 768)
        x = self.norm(x)
        return x
```

**Vision Encoder (Enhanced ViT)**:
```python
class VisionEncoder(nn.Module):
    def __init__(self, img_size=256, patch_size=16, embed_dim=768, 
                 num_layers=8, num_heads=12, dropout=0.1):
        super().__init__()
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Learnable positional embeddings (no CLS token)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        # Transformer blocks with pre-norm
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, 4.0, dropout, is_causal=False)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Weight initialization
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(self, x):
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add positional embeddings
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        return self.norm(x)
```

**Transformer Decoder with Cross-Attention**:
```python
class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=768, num_layers=4, 
                 num_heads=12, max_seq_len=1024):
        super().__init__()
        
        # Token and positional embeddings
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        
        # Decoder blocks
        self.blocks = nn.ModuleList([
            TransformerDecoderBlock(embed_dim, num_heads, 4.0, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, vocab_size)
    
    def forward(self, encoder_features, target_tokens=None, max_length=None):
        if target_tokens is not None:
            return self._forward_teacher_forcing(encoder_features, target_tokens)
        else:
            return self._forward_autoregressive(encoder_features, max_length)

class TransformerDecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio, dropout):
        super().__init__()
        
        # Self-attention (causal)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout, is_causal=True)
        
        # Cross-attention
        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, dropout, is_causal=False)
        
        # MLP
        self.norm3 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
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
```

### Training Infrastructure

**Optimizer Strategy**:
```python
# Differential learning rates
encoder_params = list(model.vision_encoder.parameters())
decoder_params = list(model.transformer_decoder.parameters())

optimizer = optim.AdamW([
    {'params': encoder_params, 'lr': config.learning_rate * 0.5},  # Lower for encoder
    {'params': decoder_params, 'lr': config.learning_rate}         # Higher for decoder
], weight_decay=config.weight_decay)
```

**Mixed Precision Training**:
```python
if config.mixed_precision and torch.cuda.is_available():
    scaler = GradScaler()
    
    with autocast():
        logits, loss = model(images, tokens)
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
```

**Validation with Sample Generation**:
```python
def generate_evaluation_samples(self, num_samples=5):
    """Generate MIDI/WAV samples during validation."""
    sample_batch = next(iter(self.val_loader))
    images = sample_batch['image'][:num_samples].to(self.device)
    
    with torch.no_grad():
        generated_tokens = self.model.generate(images, max_length=512)
    
    for i in range(num_samples):
        token_ids = generated_tokens[i].cpu().numpy()
        tokens = [self.vocabulary.id_to_token.get(id, '<UNK>') for id in token_ids]
        
        # Stop at <END> token
        if '<END>' in tokens:
            tokens = tokens[:tokens.index('<END>')]
        
        # Convert to MIDI
        midi_path = f"evaluation_samples/epoch_{self.current_epoch}_sample_{i}.mid"
        midi = self.midi_converter.semantic_tokens_to_midi(tokens, midi_path)
        
        # Convert to audio
        audio_path = f"evaluation_samples/epoch_{self.current_epoch}_sample_{i}.wav"
        self.audio_synthesizer.midi_to_audio(midi, audio_path)
```

---

## 7. Technical Deep-Dives

### A. Semantic Token Parsing (semantic_to_midi.py)

**Token Format Analysis**:
```python
# PrIMuS tokens are structured as type-parameter format:
# clef-G2, clef-F4         → Musical clef specification
# keySignature-CM, keySignature-AM → Key signatures
# timeSignature-4/4        → Time signature
# note-C4_quarter          → Pitch + duration
# rest-quarter             → Rest duration
# barline                  → Measure boundary

def _parse_note_token(self, token: str) -> Optional[Tuple[int, float]]:
    """Parse note-C4_quarter → (midi_pitch=60, duration=1.0)"""
    match = re.match(r'note-([A-G][#b]?)(\d+)_(\w+)', token)
    if not match:
        return None
    
    pitch_name, octave_str, duration_name = match.groups()
    octave = int(octave_str)
    duration = self.duration_map.get(duration_name, 1.0)
    
    # Convert pitch to MIDI number
    midi_pitch = self._pitch_to_midi(pitch_name, octave)
    return midi_pitch, duration

def _pitch_to_midi(self, pitch_name: str, octave: int) -> int:
    """Convert C4 → MIDI 60"""
    base_pitches = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    base_pitch = base_pitches[pitch_name[0]]
    
    # Apply accidentals
    if len(pitch_name) > 1:
        if pitch_name[1] == '#':
            base_pitch += 1
        elif pitch_name[1] == 'b':
            base_pitch -= 1
    
    # Calculate MIDI number (C4 = 60)
    midi_number = base_pitch + (octave + 1) * 12
    return max(0, min(127, midi_number))
```

### B. OMR Evaluation Metrics (evaluation_metrics.py)

**Symbol Accuracy (Token-Level)**:
```python
def compute_symbol_accuracy(self, predictions, targets):
    """Token-by-token correctness ignoring special tokens."""
    total_symbols = 0
    correct_symbols = 0
    
    for pred_seq, target_seq in zip(predictions, targets):
        pred_clean = self.clean_sequence(pred_seq)  # Remove <PAD>, <START>, etc.
        target_clean = self.clean_sequence(target_seq)
        
        min_len = min(len(pred_clean), len(target_clean))
        max_len = max(len(pred_clean), len(target_clean))
        
        # Count matches in overlapping region
        for i in range(min_len):
            if pred_clean[i] == target_clean[i]:
                correct_symbols += 1
        
        total_symbols += max_len
    
    return correct_symbols / total_symbols if total_symbols > 0 else 0.0
```

**Musical Metrics**:
```python
def compute_musical_metrics(self, predictions, targets):
    """Compute note and rhythm accuracy from note- tokens."""
    note_correct = rhythm_correct = 0
    note_total = rhythm_total = 0
    
    for pred_seq, target_seq in zip(predictions, targets):
        pred_tokens = [self.vocabulary.id_to_token.get(id) for id in pred_seq]
        target_tokens = [self.vocabulary.id_to_token.get(id) for id in target_seq]
        
        pred_notes = [t for t in pred_tokens if t.startswith('note-')]
        target_notes = [t for t in target_tokens if t.startswith('note-')]
        
        min_notes = min(len(pred_notes), len(target_notes))
        
        for i in range(min_notes):
            # Extract pitch (before underscore)
            pred_pitch = pred_notes[i].split('_')[0]
            target_pitch = target_notes[i].split('_')[0]
            
            if pred_pitch == target_pitch:
                note_correct += 1
            note_total += 1
            
            # Extract duration (after underscore)
            pred_duration = pred_notes[i].split('_')[1] if '_' in pred_notes[i] else 'unknown'
            target_duration = target_notes[i].split('_')[1] if '_' in target_notes[i] else 'unknown'
            
            if pred_duration == target_duration:
                rhythm_correct += 1
            rhythm_total += 1
    
    return {
        'note_accuracy': note_correct / note_total if note_total > 0 else 0.0,
        'rhythm_accuracy': rhythm_correct / rhythm_total if rhythm_total > 0 else 0.0
    }
```

### C. Advanced Training Features

**Early Stopping with Patience**:
```python
class OMRTrainer:
    def __init__(self, ...):
        self.best_val_accuracy = 0.0
        self.patience_counter = 0
        self.patience = config.early_stopping_patience
    
    def train(self):
        for epoch in range(num_epochs):
            # ... training ...
            val_metrics = self.validate_epoch()
            
            current_accuracy = val_metrics['val_symbol_accuracy']
            if current_accuracy > self.best_val_accuracy:
                self.best_val_accuracy = current_accuracy
                self.patience_counter = 0
                self.save_checkpoint(val_metrics, is_best=True)
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
```

**Cosine Annealing Schedule**:
```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=config.num_epochs,
    eta_min=config.learning_rate * 0.01  # Minimum LR = 1% of initial
)
```

---

## 8. Lessons Learned & Engineering Insights

### A. Data Engineering Lessons

**1. Rendering Stability is Critical**
- **Failed Approach**: Complex multi-tool pipelines (music21 + MuseScore)
- **Successful Approach**: Single-tool direct rendering (BYVoid)
- **Key Insight**: Fewer dependencies = higher reliability

**2. Musical Continuity Matters**
- **Problem**: Individual pages lose musical context
- **Solution**: Multi-page sequence concatenation
- **Alternative Tried**: Page-aligned MIDI splitting (too complex)
- **Key Insight**: Preserve context in input rather than splitting output

**3. Tokenization Trade-offs**
- **REMI Tokens**: Rich but complex, good for general MIDI tasks
- **PrIMuS Semantics**: Simpler, OMR-specific, easier to parse
- **Key Insight**: Match tokenization to your specific task requirements

### B. Model Architecture Insights

**1. Encoder-Decoder is Essential**
- **Why**: Sheet music understanding (encoder) + sequence generation (decoder) are different tasks
- **Alternative**: Direct image → MIDI mapping (too complex)
- **Implementation**: ViT encoder + Transformer decoder with cross-attention

**2. Attention Mechanisms**
```python
# Three types of attention used:
# 1. Encoder self-attention: spatial relationships in sheet music
# 2. Decoder self-attention (causal): autoregressive token generation
# 3. Cross-attention: connect visual features to token generation
```

**3. Sequence Length Management**
- **Challenge**: Variable-length musical pieces
- **Solution**: Fixed max length with padding/truncation + special tokens
- **Trade-off**: Some long pieces get truncated but training is stable

### C. Training Strategy Insights

**1. Differential Learning Rates**
```python
# Why: Encoder (pretrained-style) needs slower adaptation
# Decoder (task-specific) needs faster learning
encoder_lr = base_lr * 0.5
decoder_lr = base_lr * 1.0
```

**2. Mixed Precision Benefits**
- **Speed**: ~50% faster training on compatible hardware
- **Memory**: Enables larger batch sizes
- **Stability**: Gradient scaling prevents underflow

**3. Validation Strategy**
- **Metrics**: Multiple complementary measures (symbol, sequence, edit distance, musical)
- **Samples**: Generate actual MIDI/audio during training for human evaluation
- **Early Stopping**: Prevent overfitting on small datasets

### D. Inference and Deployment

**1. Model Loading Strategy**
```python
# Checkpoint contains everything needed for inference:
checkpoint = {
    'model_state_dict': model.state_dict(),
    'vocab': vocabulary.token_to_id,
    'config': vars(config),
    'training_history': history
}
```

**2. Error Handling in Production**
```python
def process_image(self, image_path):
    try:
        # Full pipeline with error recovery
        image_tensor = self.preprocess_image(image_path)
        tokens = self.generate_tokens(image_tensor)
        semantic_tokens = self.tokens_to_semantic_sequence(tokens)
        
        if semantic_tokens:
            midi = self.midi_converter.semantic_tokens_to_midi(semantic_tokens)
            audio = self.audio_synthesizer.midi_to_audio(midi)
        
        return {'success': True, 'tokens': semantic_tokens, ...}
    
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return {'success': False, 'error': str(e)}
```

---

## 9. Complete Technical Stack Summary

### Phase A (BYVoid/Keras) Stack:
- **Data**: Maestro MIDI → BYVoid rendering → sequence concatenation
- **Tokenization**: MidiTok REMI
- **Model**: Keras ViT encoder + Transformer decoder
- **Training**: tf.data pipeline, teacher forcing loss
- **Outputs**: REMI tokens → MIDI reconstruction

### Phase B (PrIMuS/PyTorch) Stack:
- **Data**: PrIMuS dataset with ground truth semantics
- **Tokenization**: PrIMuS semantic tokens with special tokens
- **Model**: PyTorch ViT encoder + Transformer decoder with cross-attention
- **Training**: AdamW, cosine scheduling, mixed precision, comprehensive metrics
- **Outputs**: Semantic tokens → MIDI → WAV with evaluation

### Key Architectural Differences:
1. **Input Processing**: Fixed patch embedding vs dynamic image handling
2. **Attention**: Simple self-attention vs full encoder-decoder cross-attention
3. **Loss**: Basic cross-entropy vs label smoothing + comprehensive metrics
4. **Generation**: Basic argmax vs configurable inference strategies
5. **Evaluation**: Training loss only vs comprehensive OMR metrics

This evolution shows progression from proof-of-concept to production-ready OMR system with proper evaluation and real dataset validation.
