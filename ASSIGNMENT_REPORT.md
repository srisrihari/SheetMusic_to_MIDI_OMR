# Assignment Report: Image-to-MIDI Optical Music Recognition (OMR)

## 1) Objective and Constraints
- **Objective**: Build a Computer Vision system that takes sheet music images as input and produces both a MIDI and a playable audio output. Preferred model family: Vision Transformer (ViT).
- **Scope**: Emphasis on engineering and data handling: dataset preparation, consistency, vocabulary/tokenization, evaluation metrics, and reproducible pipelines.
- **Constraints**:
  - Headless/CLI operation; avoid brittle GUI dependencies.
  - Modest compute: support CPU-only training with conservative defaults; scale with GPU when available.
  - Clear, documented data formats and stable file naming.
  - Practical engineering over perfect engraving; prioritize robustness and reproducibility.

## 2) Project Evolution (Two Phases)

### Phase A: Earlier BYVoid/Keras SMT Pipeline (historical work)
- Initial goal: MIDI → Sheet images (via rendering) → Image model → Token sequence → MIDI.
- Rendering attempts with music21 + MuseScore were brittle due to percussion streams and Qt/CLI inconsistencies. This path was abandoned.
- Adopted a robust approach using BYVoid renderer to convert MIDI directly to readable sheet images in headless mode.
- Data engineering decisions:
  - Standardized IDs `sm_######`; created `dataset/index.csv` with `id,image_path,midi_path,page_num,total_pages,width,height`.
  - Fixed-size padded images (e.g., 2048×3072) for stable ViT inputs.
  - Preserved continuity by concatenating consecutive pages vertically to form “sequence images” (2-page and 3-page variants), stored in `dataset/sequences_2/` and `dataset/sequences_3/` with corresponding indices.
  - Tokenization with MidiTok REMI to `dataset/tokens_seq2/*.json`. Included compatibility shims for NumPy dtypes and updated MidiTok APIs.
- Model training (Keras): ViT-style encoder + transformer decoder trained on sequence images → REMI tokens. Checkpoints saved under `checkpoints/smt_keras/`.
- Lessons: BYVoid-only rendering eliminated percussion/Qt issues; multi-page concatenation preserved musical continuity without risky measure-level splits; grayscale + fixed size stabilized training; end-to-end SMT (image→tokens) reduced error cascades.

### Phase B: Final PrIMuS/PyTorch OMR Solution (current repo)
- Switched to a real OMR dataset with ground-truth semantic annotations: **PrIMuS** (`primusCalvoRizoAppliedSciences2018`).
- Built a PyTorch encoder–decoder transformer that predicts PrIMuS semantic tokens directly from images and converts them to MIDI and WAV.
- Implemented comprehensive OMR metrics and an inference CLI that can process single images, batches, and evaluation against ground truth.

## 3) Data Handling (Final Solution)
- Expected dataset layout (auto-discovered via `config.py` or `PRIMUS_DIR` env var):
  - `primusCalvoRizoAppliedSciences2018/package_aa/.../<name>.png`
  - `primusCalvoRizoAppliedSciences2018/package_aa/.../<name>.semantic`
  - `primusCalvoRizoAppliedSciences2018/package_aa/.../<name>.mid`
- Vocabulary built from all `.semantic` files with special tokens: `<PAD>=0`, `<START>=1`, `<END>=2`, `<UNK>=3`.
- Splits: 80/10/10 train/val/test with stratified randomness; deterministic seed.
- Transforms (`data_preprocessing.get_transforms`):
  - Train: resize to 256×256, light rotation/affine, mild color jitter, normalization.
  - Val/Test: resize + normalization.
- Dataloaders use a custom collate to batch images and fixed-length token sequences (padded/truncated to `max_sequence_length`, default 1024).

## 4) Tokenization and Semantics (Final Solution)
- Semantic tokens are PrIMuS-style strings, e.g. `clef-G2`, `keySignature-CM`, `timeSignature-4/4`, `note-C4_quarter`, `rest-quarter`, `barline`.
- Dataset reader parses `.semantic` as tab-delimited tokens, inserts `<START>` and `<END>`, and pads with `<PAD>` to a fixed length.
- A `PrIMuSVocabulary` maintains `token_to_id` and `id_to_token`, saved/loaded as JSON (`models/vocabulary.json`).

## 5) Model Architecture (Final Solution)

### Vision Transformer Encoder (Detailed Architecture)
**Core Design Philosophy**: Treats sheet music images as sequences of visual patches, applying self-attention to understand spatial relationships between musical elements.

**Patch Embedding Layer (`PatchEmbedding`)**:
```python
# Input: 3×256×256 RGB sheet music image
# Process: Conv2d(in_channels=3, out_channels=768, kernel_size=16, stride=16)
# Output: (B, 256, 768) where 256 = (256/16)² patches, 768 = embedding dimension
```

**Detailed ViT Processing Flow**:
1. **Patch Extraction**: 256×256 image → 16×16 patches via Conv2d projection
   - No overlapping patches (stride = kernel_size = 16)
   - Each patch becomes a 768-dimensional embedding
   - Result: 256 patch embeddings per image

2. **Positional Encoding**: 
   - Learnable positional embeddings (not sinusoidal)
   - Shape: (1, 256, 768) added to patch embeddings
   - Enables spatial understanding of musical layout

3. **Transformer Blocks (8 layers)**:
   ```python
   # Pre-norm architecture (more stable than post-norm):
   for layer in range(8):
       # Multi-head self-attention
       normed = LayerNorm(x)
       attn_out = MultiHeadAttention(normed, normed)  # 12 heads, 64 dim each
       x = x + attn_out  # Residual connection
       
       # MLP with GELU activation
       normed = LayerNorm(x)
       mlp_out = MLP(normed)  # 768 → 3072 → 768
       x = x + mlp_out  # Residual connection
   ```

4. **Attention Mechanism Details**:
   - 12 attention heads, each with 64-dimensional keys/queries/values
   - Attention scores: `softmax(QK^T / √64)` 
   - Full spatial attention: each patch attends to all other patches
   - Enables learning of musical structures (staff lines, note groupings, beams)

5. **No CLS Token**: Unlike image classification, preserves all spatial features for decoder cross-attention

### Transformer Decoder (Sequence Generation)
**Core Design**: Autoregressive generation of semantic tokens with cross-attention to visual features.

**Token Processing**:
```python
# Token embedding: vocab_size → 768 dimensions
# Positional embedding: sequence position → 768 dimensions  
# Combined: token_emb + pos_emb for each sequence position
```

**Decoder Block Architecture (4 layers)**:
```python
for layer in range(4):
    # 1. Causal self-attention (look only at previous tokens)
    normed = LayerNorm(decoder_hidden)
    self_attn = CausalMultiHeadAttention(normed, normed)
    decoder_hidden = decoder_hidden + self_attn
    
    # 2. Cross-attention to encoder features
    normed = LayerNorm(decoder_hidden)
    cross_attn = MultiHeadAttention(normed, encoder_features)
    decoder_hidden = decoder_hidden + cross_attn
    
    # 3. MLP
    normed = LayerNorm(decoder_hidden)
    mlp_out = MLP(normed)
    decoder_hidden = decoder_hidden + mlp_out
```

**Training vs Inference Modes**:
- **Training**: Teacher forcing with `<START> token1 token2 ...` → predict `token1 token2 ... <END>`
- **Inference**: Autoregressive generation starting from `<START>`, greedy decoding until `<END>`

**Loss Function**: Cross-entropy with label smoothing (0.1), ignoring `<PAD>` tokens, gradient clipping at norm 1.0.

## 6) Training Pipeline (Final Solution)
- `train.py` orchestrates:
  - Data loading and split creation via `create_data_loaders`.
  - Vocabulary size injection into `model_config`.
  - Model creation with `create_model`.
  - `OMRTrainer` handles:
    - Optimizer: AdamW with differential learning rates (encoder LR ×0.5, decoder LR ×1.0), weight decay.
    - Scheduler: cosine annealing across epochs.
    - Mixed precision: optional (auto-enabled if CUDA and `mixed_precision=True`).
    - Gradient clipping.
    - Validation each epoch; computes OMR metrics via `OMREvaluator` (symbol/sequence/edit + musical note/rhythm accuracy and macro P/R/F1).
    - Sample generation: converts predicted tokens to MIDI (and WAV) for a few validation samples per epoch into `evaluation_samples/`.
    - Checkpointing: `models/checkpoint_epoch_{E}.pt` and `models/best_model.pt` with model state, optimizer/scheduler, metrics, vocab, and config.
    - Training history plot saved to `models/training_history.png`.

### Example logs (observed)
- `training.log` shows dataset size (e.g., 1000 samples, vocab size ~599), device selection (CPU/GPU), and epoch progress.

## 7) Evaluation and Metrics (Final Solution)
- `evaluation_metrics.py` implements:
  - Symbol accuracy (token-level), sequence accuracy (exact match), normalized edit distance.
  - Token-level macro precision/recall/F1.
  - Musical metrics: note accuracy (pitch) and rhythm accuracy (duration) over `note-` tokens.
  - Detailed report printer for per-token performance.
- `inference.py --evaluate` computes metrics on a set of image/semantic pairs and prints an overall report.

## 8) Inference & Conversion (Final Solution)
- `inference.py` CLI:
  - Single image: preprocess → generate token IDs → map to semantic tokens → save `.semantic` → convert to `.mid` and `.wav`.
  - Batch processing for a directory.
  - Evaluation mode with ground-truth semantics directory.
- `semantic_to_midi.py`:
  - Parses semantic tokens to MIDI with clef/key/time handling, durations, and rests; saves `.mid`.
  - Synthesizes audio via `pretty_midi` to `.wav` (22.05 kHz) with normalization.

## 9) File-by-File Overview (Final Solution)
- `config.py`: Dataclasses for `ModelConfig`, `DataConfig`, `TrainingConfig`, `EvaluationConfig`; GPU detection; PRIMuS auto-discovery; directory creation.
- `data_preprocessing.py`: `PrIMuSVocabulary`, `PrIMuSDataset`, transforms, loaders, and splits; vocabulary save/load utilities.
- `model.py`: Patch embedding; encoder/decoder transformer; training and generation APIs; model factory.
- `train.py`: Trainer with optimizer/scheduler/AMP/checkpointing; validation metrics; evaluation sample generation; history plotting.
- `evaluation_metrics.py`: Symbol/sequence/edit distance; macro P/R/F1; musical note/rhythm metrics; detailed report utilities.
- `semantic_to_midi.py`: Semantic parsing, MIDI creation, audio synthesis; helpers for note/rest/key/time/clef parsing.
- `inference.py`: CLI for single/batch processing and evaluation; loads model/vocab from checkpoint and routes outputs.
- `quick_train_test.py`: Smoke test for dataloading, forward pass, a few optimizer steps, and short inference.
- `requirements.txt`: Pinned library expectations (PyTorch 2.x, torchvision, pretty_midi, soundfile, editdistance, etc.).

## 10) Reproducibility & Commands (Final Solution)

### Setup
```bash
cd /home/sri/Documents/Finale
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PRIMUS_DIR=/absolute/path/to/primusCalvoRizoAppliedSciences2018
```

### Quick smoke test (optional)
```bash
python quick_train_test.py
```

### Train
```bash
python train.py
# Artifacts: models/checkpoint_epoch_*.pt, models/best_model.pt, models/vocabulary.json,
#            models/training_history.png, evaluation_samples/*.mid/.wav
```

### Inference
```bash
# Single image
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/sheet.png

# Batch directory
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/images_dir \
  --batch
```

### Evaluate on ground truth
```bash
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/test_images \
  --semantic_dir /absolute/path/to/test_semantics \
  --evaluate
```

### Outputs
- Inference: `inference_outputs/<name>_<timestamp>.semantic|.mid|.wav`
- Validation samples: `evaluation_samples/epoch_E_sample_i.mid|.wav`
- Checkpoints & plots: `models/`

## 11) Results & Observations
- The final PyTorch solution produces semantic tokens that convert to playable MIDI and WAV.
- Training on CPU is slow; GPU enables AMP and larger batch sizes. Default configs are CPU-safe (batch size 8, num_workers 0).
- Early logs indicate stable dataloading and decreasing losses; vocabulary sizes depend on dataset coverage (e.g., ~599 in a sample run).

## 12) Notebook Index (Historical Work)

### Core Pipeline Notebooks:
- **`smt_pipeline_2004.ipynb`**: End-to-end pipeline rendering first 25 2004 Maestro MIDIs with BYVoid, building 2/3-page sequences, tokenizing with REMI, and training a Keras ViT+decoder for one epoch.
- **`smt_keras.ipynb`**: Clean SMT training on prebuilt sequence datasets; focuses on tf.data and model stability.
- **`train_vit_seq2_keras.ipynb`**: Keras training targeting `sequences_2` datasets with ViT encoder and transformer decoder.
- **`train_vit_seq2.ipynb`**: PyTorch prototype for sequence-based ViT training (heavier, baseline experiments).

### Data Generation Notebooks:
- **`midi_to_sheet_multi_page.ipynb`**: Multi-page handling experiments and concatenation logic.
- **`midi_to_sheet_images.ipynb`**: MIDI-to-sheet rendering experiments and image normalization.
- **`midi_to_sheet_sequences.ipynb`**: Sequence dataset construction (2/3-page vertical concatenation) and indexing.
- **`midi_to_sheet_byvoid_clean.ipynb`**: BYVoid-only rendering pipeline with standardized IDs and metadata.
- **`midi_to_sheet_byvoid_fresh.ipynb`**: Fresh run for BYVoid rendering validating reproducibility on new inputs.
- **`midi_to_sheet_clean.ipynb`**: Cleanup and refactors across MIDI→sheet stages and data hygiene.

## 13) Historical Work Recap (BYVoid/Keras)
- Abandoned MuseScore/music21 rendering due to instability.
- BYVoid-only rendering yielded robust, fixed-size images with clean IDs and metadata.
- Multi-page concatenations (2/3 pages) preserved musical continuity and simplified modeling.
- Tokenization stabilized with MidiTok and compatibility shims.
- Keras pipelines validated end-to-end SMT feasibility; current repository supersedes them with a PrIMuS-supervised PyTorch implementation and richer evaluation.

---