# 🎼 Finale: OMR Vision Transformer (Image → Semantics → MIDI → Audio)

State-of-the-art Vision Transformer for Optical Music Recognition on PrIMuS. Encoder-decoder ViT generates semantic tokens that are converted to MIDI and audio. Includes a full training pipeline, evaluation metrics, and inference utilities.

![Architecture](https://img.shields.io/badge/Architecture-ViT%20Encoder--Decoder-blue) ![Dataset](https://img.shields.io/badge/Dataset-PrIMuS-green) ![Language](https://img.shields.io/badge/PyTorch-2.x-orange)

## 🔑 Highlights (based on current code and outputs)
- **True PrIMuS supervision**: loads ground-truth `.semantic` files and builds a vocabulary.
- **ViT encoder + Transformer decoder**: causal self-attention with cross-attention to image features.
- **OMR metrics implemented**: symbol accuracy, sequence accuracy, normalized edit distance, macro F1, note/rhythm accuracy.
- **End-to-end artifacts**: checkpoints, vocabulary, validation samples (MIDI/WAV), and inference outputs.

## 📁 Project Structure
```
Finale/
├── config.py                 # Model/data/training/eval configs + PRIMuS auto-discovery
├── data_preprocessing.py     # Dataset, vocabulary, transforms, loaders, splits
├── model.py                  # ViT encoder + Transformer decoder model
├── evaluation_metrics.py     # OMR metrics (symbol/sequence/edit/musical)
├── semantic_to_midi.py       # Semantic tokens → MIDI → WAV
├── train.py                  # Trainer (optim, scheduler, AMP, checkpoints, samples)
├── inference.py              # Inference/evaluation CLI
├── quick_train_test.py       # 2–3 step smoke-test for training loop
├── requirements.txt
└── README.md
```

## ⚙️ Setup
```bash
cd /home/sri/Documents/Finale
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 📦 Data
- Dataset: `PrIMuS (primusCalvoRizoAppliedSciences2018)` with subfolders `package_aa`, `package_ab`, ...
- Each sample folder contains: `<name>.png`, `<name>.semantic`, `<name>.mid`.
- Point the project to your dataset in one of two ways:
  - Set environment variable (recommended):
    ```bash
    export PRIMUS_DIR=/absolute/path/to/primusCalvoRizoAppliedSciences2018
    ```
  - Or place the dataset adjacent to the repo root as:
    - `../primusCalvoRizoAppliedSciences2018` (auto-discovered per `config.py`).

You will see a startup log like:
```
📁 Configuration loaded:
   - Device: cuda|cpu
   - PrIMuS data: /path/to/primusCalvoRizoAppliedSciences2018
   - Image size: (256, 256)
   - Batch size: 8
```

## 🧪 Quick Smoke Test (optional)
```bash
python quick_train_test.py
```
Runs a few mini-steps on reduced settings (128×128, short sequences) to verify dataloading, forward pass, and a few optimizer steps.

## 🚀 Training
```bash
python train.py
```
What happens:
- Loads PrIMuS, creates 80/10/10 train/val/test split, builds vocabulary.
- Updates `model_config.vocab_size` accordingly.
- Trains with AdamW + cosine schedule; differential LR for encoder/decoder; gradient clipping; optional AMP.
- Saves artifacts under `models/` by default:
  - `models/checkpoint_epoch_{E}.pt`
  - `models/best_model.pt` (when validation improves)
  - `models/training_history.png`
  - `models/vocabulary.json` (also saved in checkpoint)
- Writes validation samples under `evaluation_samples/` (e.g., `epoch_0_sample_0.mid/.wav`).

Notes:
- Device auto-selects CUDA if available (`training_config.device`).
- Default batch size is conservative for CPU; adjust in `config.py` if you have GPU memory.

## 🔎 Inference
Single image:
```bash
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/sheet.png
```

Batch directory:
```bash
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/images_dir \
  --batch
```

Evaluate against ground truth:
```bash
python inference.py \
  --model_path models/best_model.pt \
  --image_path /absolute/path/to/test_images \
  --semantic_dir /absolute/path/to/test_semantics \
  --evaluate
```

Outputs (default): saved to `inference_outputs/` as:
- `<name>_<timestamp>.semantic` (tab-delimited tokens)
- `<name>_<timestamp>.mid`
- `<name>_<timestamp>.wav`

Vocabulary handling:
- The vocabulary is embedded in checkpoints; `--vocab_path` is optional.

## 🧮 Metrics (as implemented)
- **Symbol accuracy** (token-level)
- **Sequence accuracy** (exact match)
- **Normalized edit distance** (Levenshtein)
- **Macro precision/recall/F1** (token-level)
- **Note accuracy** (pitch component of `note-` tokens)
- **Rhythm accuracy** (duration component of `note-` tokens)

Use `inference.py --evaluate` for dataset-level evaluation; a detailed report is printed.

## 🏗️ Model Overview (from code)
- Input: 3×256×256 RGB; patch size 16; learned positional embeddings.
- Encoder: 8 transformer blocks (LayerNorm pre-norm, GELU MLPs, MHSA).
- Decoder: 4 transformer blocks (causal self-attn + cross-attn), learned token/pos embeddings, max seq len 1024.
- Loss: CrossEntropy with label smoothing, `<PAD>` ignored.

## 🔧 Configuration
See `config.py` for:
- `ModelConfig`: `image_size`, `patch_size`, `encoder_layers`, `decoder_layers`, `hidden_size`, `num_attention_heads`, `max_sequence_length`, etc.
- `DataConfig`: `primus_data_dir`, `image_size`, `batch_size`, workers, normalization.
- `TrainingConfig`: epochs, learning rate, weight decay, scheduler, AMP, early stopping, logging.
- `EvaluationConfig`: toggles for MIDI/WAV sample generation and sample counts.

Environment shortcuts:
- `PRIMUS_DIR` can override dataset path.

## 📊 Observed Artifacts (this repo)
- Example inference outputs under `inference_outputs/` (e.g., `.mid`, `.semantic`, `.wav` with timestamps).
- `training.log` contains detailed loader/model parameter logs and epoch 0 progress on CPU.
- `training_history.png` and `best_model.pt` may appear either in repo root or under `models/` depending on when they were produced; current code saves to `models/`.

## 🧰 Requirements
Install from `requirements.txt` (PyTorch 2.x, torchvision, pretty_midi, soundfile, editdistance, etc.). On some systems, `pretty_midi` may require system audio libs.

## 🔬 Repro Tips
- Start with `quick_train_test.py` to validate setup.
- If CPU-only, keep default batch size; on GPU increase `batch_size` and enable `mixed_precision`.
- Ensure all three files exist for each sample (`.png`, `.semantic`, `.mid`). Missing files are skipped with a warning.

## 📄 Citation and References
- ViT: "An Image is Worth 16x16 Words"; Transformer: "Attention Is All You Need"; PrIMuS dataset docs.

— Built for practical OMR research and demos. 🎶
