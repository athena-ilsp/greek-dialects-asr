import argparse
import csv
import os

import numpy as np
import pandas as pd
import torch
from asr_text_normalizer.normalizer import normalize_string
from datasets import load_dataset
from jiwer import cer, wer


class WhisperEvaluator:
    """Wrapper class to handle both OpenAI Whisper and HuggingFace Whisper models"""

    def __init__(self, model_name, language=None, force_openai=False):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        # Determine which library to use
        openai_models = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]
        self.use_transformers = not (model_name in openai_models or force_openai)
        
        if self.use_transformers:
            print(f"Loading HuggingFace Whisper model: {model_name}")
            print(f"Device: {self.device}, dtype: {self.torch_dtype}")
            
            from transformers import AutoModelForSpeechSeq2Seq, WhisperProcessor, pipeline
            
            # Load model
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            model.to(self.device)
            
            # Load processor - try from model, fallback to base whisper-medium if missing
            try:
                processor = WhisperProcessor.from_pretrained(model_name)
            except (OSError, ValueError) as e:
                print(f"Warning: Could not load processor from {model_name}")
                print(f"Falling back to openai/whisper-medium processor")
                processor = WhisperProcessor.from_pretrained("openai/whisper-medium")
            
            # Create pipeline
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                torch_dtype=self.torch_dtype,
                device=self.device,
            )
            
            # Get default language from model config if available
            if hasattr(model.generation_config, 'language'):
                self.default_language = model.generation_config.language
            else:
                self.default_language = language
                
        else:
            print(f"Loading OpenAI Whisper model: {model_name}")
            import whisper
            self.model = whisper.load_model(model_name)
            self.default_language = language

    def transcribe(self, audio_data, language=None):
        """Transcribe audio using either OpenAI Whisper or HuggingFace pipeline"""
        # Extract audio array if it's a dict
        if isinstance(audio_data, dict):
            audio_array = audio_data["array"]
            sampling_rate = audio_data.get("sampling_rate", 16000)
        else:
            audio_array = audio_data
            sampling_rate = 16000
        
        # Ensure float32 dtype for compatibility
        if isinstance(audio_array, np.ndarray) and audio_array.dtype != np.float32:
            audio_array = audio_array.astype(np.float32)

        if self.use_transformers:
            # Use HuggingFace pipeline
            # Prepare audio input
            audio_input = {
                "array": audio_array,
                "sampling_rate": sampling_rate
            }
            
            # Set generation kwargs
            generate_kwargs = {}
            if language or self.default_language:
                generate_kwargs["language"] = language or self.default_language
                generate_kwargs["task"] = "transcribe"
            
            # Transcribe with batch_size=1 to avoid warnings
            result = self.pipe(
                audio_input,
                generate_kwargs=generate_kwargs if generate_kwargs else None,
                batch_size=1
            )
            transcription = result["text"]
        else:
            # Use OpenAI Whisper
            result = self.model.transcribe(
                audio_array, 
                language=language or self.default_language
            )
            transcription = result["text"]
        
        return transcription


def compute_wer_and_cer(reference, hypothesis):
    """Compute WER and CER, handling empty references"""
    if not reference or not reference.strip():
        print(
            f"Warning: Empty reference detected - "
            f"Reference: '{reference}', Hypothesis: '{hypothesis}'"
        )
        return None, None
    
    word_error = wer(reference=reference, hypothesis=hypothesis)
    character_error = cer(reference=reference, hypothesis=hypothesis)
    return word_error, character_error


def normalize(text_str, lang_code=None):
    """Normalize text using asr_text_normalizer"""
    return normalize_string(
        txt=text_str,
        lang=lang_code,
        do_lowercase=True,
        remove_accents=False,
        lexicalize_dates_and_numbers=True if lang_code else False,
        remove_punctuation=True,
    )


def process_csv_dataset(evaluator, csv_path, output_path, language):
    """Process CSV dataset and compute WER/CER"""
    total_wer = 0
    total_cer = 0
    total_sentences = 0
    skipped = 0

    with open(csv_path, newline="", encoding="utf-8") as csvfile, open(
        output_path, "w", encoding="utf-8"
    ) as outfile:
        reader = csv.DictReader(csvfile)
        writer = csv.writer(outfile)
        writer.writerow(["path", "reference", "transcription", "wer", "cer"])
        
        for idx, row in enumerate(reader):
            if idx % 10 == 0:
                print(f"Processing example {idx}...")
            
            audio_path = row["path"]
            reference_sentence = row["sentence"]
            
            # Normalize reference
            normalized_reference = normalize(reference_sentence, lang_code=language)
            
            # Transcribe
            transcription = evaluator.transcribe(audio_path, language)
            normalized_transcription = normalize(transcription, lang_code=language)
            
            # Handle spurious Whisper output
            if normalized_transcription == "υπότιτλοι authorwave":
                normalized_transcription = ""

            # Compute metrics
            wer_score, cer_score = compute_wer_and_cer(
                normalized_reference, normalized_transcription
            )
            
            # Skip if empty reference
            if wer_score is None:
                skipped += 1
                continue
            
            writer.writerow([
                audio_path,
                normalized_reference,
                normalized_transcription,
                f"{wer_score:.4f}",
                f"{cer_score:.4f}"
            ])

            total_wer += wer_score
            total_cer += cer_score
            total_sentences += 1

    if skipped > 0:
        print(f"Skipped {skipped} examples with empty references")
    
    if total_sentences > 0:
        average_wer = (total_wer / total_sentences) * 100
        average_cer = (total_cer / total_sentences) * 100
        print(f"\nTotal WER: {average_wer:.2f}%")
        print(f"Total CER: {average_cer:.2f}%")
    else:
        print("No valid examples to evaluate")


def process_hf_dataset(evaluator, dataset_path, output_path, language, split="test"):
    """Process HuggingFace dataset and compute WER/CER"""
    # Load dataset
    print(f"Loading dataset '{dataset_path}' (split: {split})...")
    
    if dataset_path.endswith(".parquet"):
        # Load from parquet file
        df = pd.read_parquet(dataset_path)
        dataset = {"audio": df["audio"].tolist(), "normalized_text": df["normalized_text"].tolist()}
        dataset_size = len(df)
    elif os.path.isdir(dataset_path):
        # Load from local directory
        dataset = load_dataset(dataset_path, split=split)
        dataset_size = len(dataset)
    else:
        # Load from HuggingFace Hub
        dataset = load_dataset(dataset_path, split=split)
        dataset_size = len(dataset)
    
    print(f"Dataset loaded. Total examples: {dataset_size}")
    
    # Use batch processing for HuggingFace pipeline
    if evaluator.use_transformers:
        print("Running batch inference with HuggingFace pipeline...")
        
        # Prepare all audio inputs
        audio_inputs = []
        reference_sentences = []
        audio_paths = []
        
        for idx in range(dataset_size):
            audio_data = dataset["audio"][idx]
            reference_sentences.append(dataset["normalized_text"][idx])
            
            # Prepare audio input for pipeline
            if isinstance(audio_data, dict):
                audio_inputs.append({
                    "array": audio_data["array"],
                    "sampling_rate": audio_data.get("sampling_rate", 16000)
                })
                audio_paths.append(audio_data.get("path", f"example_{idx}"))
            else:
                audio_inputs.append(audio_data)
                audio_paths.append(f"example_{idx}")
        
        # Set generation kwargs
        generate_kwargs = {}
        if language or evaluator.default_language:
            generate_kwargs["language"] = language or evaluator.default_language
            generate_kwargs["task"] = "transcribe"
        
        # Batch process with pipeline
        print("Transcribing all examples...")
        results = evaluator.pipe(
            audio_inputs,
            generate_kwargs=generate_kwargs if generate_kwargs else None,
            batch_size=8  # Process 8 at a time
        )
        
        # Extract transcriptions
        transcriptions = [r["text"] for r in results]
        
    else:
        # Sequential processing for OpenAI Whisper
        print("Running sequential inference with OpenAI Whisper...")
        transcriptions = []
        audio_paths = []
        reference_sentences = []
        
        for idx in range(dataset_size):
            if idx % 10 == 0:
                print(f"Processing example {idx + 1}/{dataset_size}...")
            
            audio_data = dataset["audio"][idx]
            reference_sentences.append(dataset["normalized_text"][idx])
            
            # Transcribe
            transcription = evaluator.transcribe(audio_data, language)
            transcriptions.append(transcription)
            
            # Get audio path
            if isinstance(audio_data, dict):
                audio_paths.append(audio_data.get("path", f"example_{idx}"))
            else:
                audio_paths.append(f"example_{idx}")
    
    # Compute metrics and write results
    print("Computing metrics...")
    total_wer = 0
    total_cer = 0
    total_sentences = 0
    skipped = 0

    with open(output_path, "w", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(["path", "reference", "transcription", "wer", "cer"])
        
        for idx, (transcription, reference_sentence, audio_file) in enumerate(
            zip(transcriptions, reference_sentences, audio_paths)
        ):
            # Normalize transcription
            normalized_transcription = normalize(transcription, lang_code=language)
            
            # Handle spurious Whisper output
            if normalized_transcription == "υπότιτλοι authorwave":
                normalized_transcription = ""
            
            # Compute metrics
            wer_score, cer_score = compute_wer_and_cer(
                reference_sentence, normalized_transcription
            )
            
            # Skip if empty reference
            if wer_score is None:
                skipped += 1
                continue
            
            writer.writerow([
                audio_file,
                reference_sentence,
                normalized_transcription,
                f"{wer_score:.4f}",
                f"{cer_score:.4f}"
            ])

            total_wer += wer_score
            total_cer += cer_score
            total_sentences += 1

    if skipped > 0:
        print(f"Skipped {skipped} examples with empty references")
    
    if total_sentences > 0:
        average_wer = (total_wer / total_sentences) * 100
        average_cer = (total_cer / total_sentences) * 100
        print(f"\nTotal WER: {average_wer:.2f}%")
        print(f"Total CER: {average_cer:.2f}%")
    else:
        print("No valid examples to evaluate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Whisper models (OpenAI or HuggingFace) on audio datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Path to HuggingFace dataset, parquet file, or local dataset directory"
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to use"
    )
    parser.add_argument(
        "--csv-dataset",
        type=str,
        help="Path to CSV file with 'path' and 'sentence' columns"
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Model name: OpenAI models (tiny/base/small/medium/large/large-v2/large-v3), "
             "HuggingFace models (openai/whisper-large-v3), or path to fine-tuned model. "
             "HuggingFace transformers is used by default unless model is an OpenAI base model."
    )
    parser.add_argument(
        "--force-openai",
        action="store_true",
        help="Force use of OpenAI whisper library even for non-standard model names"
    )
    parser.add_argument(
        "--language",
        default="el",
        help="Language code (e.g., 'el' for Greek)"
    )
    parser.add_argument(
        "--results",
        default="results_whisper.csv",
        help="Output CSV file path"
    )
    args = parser.parse_args()

    # Validate inputs
    if not args.dataset and not args.csv_dataset:
        parser.error("Either --dataset or --csv-dataset must be provided")

    # Create evaluator
    evaluator = WhisperEvaluator(
        args.model_name, 
        language=args.language,
        force_openai=args.force_openai
    )

    # Run evaluation
    if args.csv_dataset:
        print(f"Evaluating on CSV dataset: {args.csv_dataset}")
        process_csv_dataset(evaluator, args.csv_dataset, args.results, args.language)
    else:
        print(f"Evaluating on HuggingFace dataset: {args.dataset}")
        process_hf_dataset(evaluator, args.dataset, args.results, args.language, args.split)
    
    print(f"\nResults saved to: {args.results}")