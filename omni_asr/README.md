# OmniASR Evaluation Script

Comprehensive evaluation script for Meta's OmniASR models using Hugging Face datasets.

## Features

- ✅ Support for all OmniASR model variants (300M to 7B parameters)
- ✅ WER (Word Error Rate) and CER (Character Error Rate) metrics
- ✅ Batch processing for efficient evaluation
- ✅ Support for both Hugging Face Hub and local datasets
- ✅ Language conditioning support
- ✅ Detailed per-sample results
- ✅ Automatic device detection (CPU/GPU)
- ✅ Streaming mode for large datasets

## Installation

First, install the required dependencies:

```bash
# Install omnilingual-asr package
pip install omnilingual-asr

# Install additional dependencies
pip install datasets evaluate pandas tqdm torch

# Install audio support (if needed)
# macOS:
brew install libsndfile

# Linux:
sudo apt-get install libsndfile1
```

## Supported Models

The script supports all OmniASR models:

| Model Card | Type | Parameters | Best For |
|------------|------|------------|----------|
| `omniASR_CTC_300M` | CTC | 325M | Fast inference |
| `omniASR_CTC_1B` | CTC | 975M | Balanced speed/accuracy |
| `omniASR_CTC_3B` | CTC | 3.1B | Higher accuracy |
| `omniASR_CTC_7B` | CTC | 6.5B | Best CTC accuracy |
| `omniASR_LLM_300M` | LLM | 1.6B | Language conditioning |
| `omniASR_LLM_1B` | LLM | 2.3B | Better language conditioning |
| `omniASR_LLM_3B` | LLM | 4.4B | High-quality transcription |
| `omniASR_LLM_7B` | LLM | 7.8B | Best overall accuracy |
| `omniASR_LLM_7B_ZS` | Zero-shot | 7.8B | Zero-shot capabilities |

## Usage

### Basic Usage with Hugging Face Dataset

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --output-dir "./results"
```

### Evaluate with Local Dataset

```bash
python evaluate_omniasr.py \
    --local-dataset "./path/to/dataset" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --output-dir "./results"
```

### With Language Conditioning

If your dataset has a language column:

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --lang-column "language" \
    --output-dir "./results"
```

Or specify a default language:

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --default-lang "ell_Grek" \
    --output-dir "./results"
```

### Custom Column Names

If your dataset uses different column names:

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --split "test" \
    --audio-column "audio_file" \
    --text-column "transcription" \
    --output-dir "./results"
```

### Batch Size and Performance

Adjust batch size based on your GPU memory:

```bash
# Larger batch for faster processing (requires more memory)
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --batch-size 16 \
    --output-dir "./results"

# Smaller batch for limited memory
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --batch-size 4 \
    --output-dir "./results"
```

### Evaluate Subset of Data

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --max-samples 100 \
    --output-dir "./results"
```

### Force CPU Usage

```bash
python evaluate_omniasr.py \
    --dataset-name "username/your-dataset" \
    --device "cpu" \
    --output-dir "./results"
```

### Complete Example with All Options

```bash
python evaluate_omniasr.py \
    --dataset-name "username/greek-asr-dataset" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --audio-column "audio" \
    --text-column "normalized_text" \
    --default-lang "ell_Grek" \
    --batch-size 8 \
    --max-samples 500 \
    --output-dir "./evaluation_results" \
    --experiment-name "greek_test_run" \
    --device "cuda"
```

## Language Codes

OmniASR supports 1600+ languages. Languages follow the format `{language_code}_{script}`:

Common examples:
- `eng_Latn` - English (Latin script)
- `ell_Grek` - Greek (Greek script)
- `deu_Latn` - German (Latin script)
- `cmn_Hans` - Mandarin Chinese (Simplified)
- `ara_Arab` - Arabic (Arabic script)
- `rus_Cyrl` - Russian (Cyrillic script)
- `jpn_Jpan` - Japanese (Japanese script)
- `hin_Deva` - Hindi (Devanagari script)

You can programmatically check supported languages:

```python
from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
print(f"Total supported languages: {len(supported_langs)}")
print(supported_langs)
```

## Output Files

The script generates three output files:

1. **`{experiment_name}_summary.json`** - Overall metrics
   ```json
   {
     "model": "omniASR_LLM_7B",
     "total_samples": 1000,
     "total_time_seconds": 450.23,
     "avg_time_per_sample": 0.45,
     "wer": 12.34,
     "cer": 4.56,
     "device": "cuda"
   }
   ```

2. **`{experiment_name}_detailed.csv`** - Per-sample results
   - audio_path
   - reference (ground truth)
   - prediction (model output)
   - wer (per-sample WER)
   - cer (per-sample CER)
   - language (if available)

3. **`{experiment_name}_detailed.parquet`** - Same as CSV but in Parquet format (better for large files)

## Dataset Format

Your dataset should have the following structure:

### For Hugging Face Hub datasets:
```python
{
    "audio": <audio data or path>,
    "normalized_text": "ground truth transcription",
    "language": "ell_Grek"  # optional
}
```

### For local datasets:
Place parquet files in a directory:
```
dataset/
├── train.parquet
├── validation.parquet
└── test.parquet
```

Each parquet file should contain:
- `audio` column: Audio data or paths
- `normalized_text` column: Reference transcriptions
- `language` column (optional): Language codes

## Performance Tips

1. **GPU Memory**: 
   - 7B models require ~17GB VRAM (batch_size=1)
   - Use smaller models or reduce batch size if OOM errors occur

2. **Speed**:
   - CTC models are ~16-96x faster than LLM models
   - Use CTC variants if speed is critical
   - LLM models provide better accuracy with language conditioning

3. **Batch Size**:
   - Larger batches = faster throughput
   - Start with batch_size=8 and adjust based on memory

4. **Streaming**:
   - Use `--streaming` for very large datasets that don't fit in memory

## Troubleshooting

### Audio Format Issues
If you encounter audio loading errors, ensure `libsndfile` is installed:
```bash
# macOS
brew install libsndfile

# Linux
sudo apt-get install libsndfile1
```

### Out of Memory
Reduce batch size or use a smaller model:
```bash
python evaluate_omniasr.py \
    --model-card "omniASR_CTC_1B" \
    --batch-size 2 \
    --dataset-name "username/dataset"
```

### CUDA Not Available
Force CPU usage:
```bash
python evaluate_omniasr.py \
    --device "cpu" \
    --dataset-name "username/dataset"
```

## Example: Evaluating Greek ASR Dataset

```bash
# Evaluate Greek dataset with language conditioning
python evaluate_omniasr.py \
    --dataset-name "username/greek-asr" \
    --split "test" \
    --model-card "omniASR_LLM_7B" \
    --text-column "normalized_text" \
    --default-lang "ell_Grek" \
    --batch-size 8 \
    --output-dir "./greek_results" \
    --experiment-name "greek_evaluation"
```


