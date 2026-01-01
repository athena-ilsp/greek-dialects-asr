#!/usr/bin/env python3
"""
Evaluation script for Meta's OmniASR-LLM-7B model using Hugging Face datasets.
Supports WER, CER, and other ASR metrics calculation.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import soundfile as sf
import torch
from datasets import load_dataset
from jiwer import cer, wer
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from tqdm import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class OmniASREvaluator:
    """Evaluator for OmniASR models on ASR tasks."""

    def __init__(
        self,
        model_card: str = "omniASR_LLM_7B",
        device: Optional[str] = None,
    ):
        """
        Initialize the evaluator.

        Args:
            model_card: Model card name (e.g., "omniASR_LLM_7B", "omniASR_CTC_7B")
            device: Device to use for inference ("cuda", "cpu", or None for auto)
        """
        self.model_card = model_card

        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Using device: {self.device}")
        logger.info(f"Loading model: {model_card}")

        # Initialize the ASR pipeline
        self.pipeline = ASRInferencePipeline(model_card=model_card)

        logger.info("Model and metrics loaded successfully")

    def load_dataset_from_hub(
        self,
        dataset_name: str,
        split: str = "test",
        audio_column: str = "audio",
        text_column: str = "normalized_text",
        lang_column: Optional[str] = None,
        streaming: bool = False,
        max_samples: Optional[int] = None,
    ):
        """
        Load dataset from Hugging Face Hub.

        Args:
            dataset_name: Name of the dataset on HF Hub
            split: Dataset split to use
            audio_column: Name of the audio column
            text_column: Name of the reference text column
            lang_column: Name of the language column (optional)
            streaming: Whether to use streaming mode
            max_samples: Maximum number of samples to evaluate

        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset: {dataset_name}, split: {split}")

        dataset = load_dataset(
            dataset_name,
            split=split,
            streaming=streaming,
        )

        if max_samples:
            if streaming:
                dataset = dataset.take(max_samples)
            else:
                dataset = dataset.select(range(min(max_samples, len(dataset))))

        self.audio_column = audio_column
        self.text_column = text_column
        self.lang_column = lang_column

        logger.info(f"Dataset loaded successfully")
        return dataset

    def load_dataset_from_local(
        self,
        data_dir: str,
        split: str = "test",
        audio_column: str = "audio",
        text_column: str = "normalized_text",
        lang_column: Optional[str] = None,
    ):
        """
        Load dataset from local parquet files.

        Args:
            data_dir: Directory containing parquet files
            split: Dataset split to use (looks for {split}.parquet)
            audio_column: Name of the audio column
            text_column: Name of the reference text column
            lang_column: Name of the language column (optional)

        Returns:
            Loaded dataset
        """
        logger.info(f"Loading local dataset from: {data_dir}")

        data_path = Path(data_dir) / f"{split}.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

        dataset = load_dataset("parquet", data_files=str(data_path), split="train")

        self.audio_column = audio_column
        self.text_column = text_column
        self.lang_column = lang_column

        logger.info(f"Local dataset loaded successfully")
        return dataset

    def transcribe_batch(
        self,
        audio_data: List[Dict],
        languages: Optional[List[str]] = None,
        batch_size: int = 8,
    ) -> List[str]:
        """
        Transcribe a batch of audio files.

        Args:
            audio_data: List of audio dictionaries with 'waveform' and 'sample_rate'
            languages: List of language codes (optional)
            batch_size: Batch size for inference

        Returns:
            List of transcriptions
        """
        if languages is None:
            # Use without language conditioning
            transcriptions = self.pipeline.transcribe(
                audio_data,
                batch_size=batch_size,
            )
        else:
            # Use with language conditioning
            transcriptions = self.pipeline.transcribe(
                audio_data,
                lang=languages,
                batch_size=batch_size,
            )

        return transcriptions

    def evaluate_dataset(
        self,
        dataset,
        batch_size: int = 8,
        default_lang: Optional[str] = None,
        normalize_fn: Optional[callable] = None,
    ) -> Dict:
        """
        Evaluate model on a dataset.

        Args:
            dataset: Dataset to evaluate on
            batch_size: Batch size for inference
            default_lang: Default language code if lang_column not specified
            normalize_fn: Optional function to normalize text before comparison

        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Starting evaluation...")

        predictions = []
        references = []
        audio_paths = []
        languages = []

        # Collect all samples
        samples = []
        for sample in tqdm(dataset, desc="Loading samples"):
            samples.append(sample)

        total_samples = len(samples)
        logger.info(f"Total samples to evaluate: {total_samples}")

        # Process in batches
        start_time = time.time()

        for i in tqdm(range(0, total_samples, batch_size), desc="Transcribing"):
            batch = samples[i : i + batch_size]

            # Extract audio data in the correct format
            batch_audio_data = []
            batch_audio_paths = []

            for sample in batch:
                audio = sample[self.audio_column]

                # Handle different audio formats
                if isinstance(audio, dict):
                    if "array" in audio and "sampling_rate" in audio:
                        # Already in correct format (HF datasets format)
                        batch_audio_data.append(
                            {
                                "waveform": audio["array"],
                                "sample_rate": audio["sampling_rate"],
                            }
                        )
                        # Try to get path if available
                        audio_path = audio.get("path", f"sample_{i}")
                        batch_audio_paths.append(audio_path)
                    elif "path" in audio:
                        # Load from path in audio dict
                        audio_path = audio["path"]
                        waveform, sample_rate = sf.read(audio_path)
                        batch_audio_data.append(
                            {"waveform": waveform, "sample_rate": sample_rate}
                        )
                        batch_audio_paths.append(audio_path)
                    else:
                        logger.warning(f"Unknown audio dict format: {audio.keys()}")
                        raise ValueError(
                            f"Cannot handle audio dict with keys: {audio.keys()}"
                        )
                elif isinstance(audio, str):
                    # Load from file path string
                    waveform, sample_rate = sf.read(audio)
                    batch_audio_data.append(
                        {"waveform": waveform, "sample_rate": sample_rate}
                    )
                    batch_audio_paths.append(audio)
                else:
                    logger.warning(f"Unknown audio format: {type(audio)}")
                    raise ValueError(f"Cannot handle audio of type: {type(audio)}")

            # Extract languages if available
            batch_langs = None
            if self.lang_column and self.lang_column in batch[0]:
                batch_langs = [sample[self.lang_column] for sample in batch]
            elif default_lang:
                batch_langs = [default_lang] * len(batch)

            # Log first batch for debugging
            if i == 0:
                logger.info(f"First audio path: {batch_audio_paths[0]}")
                logger.info(
                    f"First audio shape: {batch_audio_data[0]['waveform'].shape}"
                )
                logger.info(
                    f"First audio sample rate: {batch_audio_data[0]['sample_rate']}"
                )
                logger.info(f"Languages being passed: {batch_langs}")

            # Transcribe batch
            try:
                batch_predictions = self.transcribe_batch(
                    batch_audio_data,
                    languages=batch_langs,
                    batch_size=batch_size,
                )

                # Log first batch predictions
                if i == 0:
                    logger.info(f"First prediction: '{batch_predictions[0]}'")
                    logger.info(f"Prediction length: {len(batch_predictions[0])}")

                # Extract references
                batch_references = [sample[self.text_column] for sample in batch]

                # Apply normalization if provided
                if normalize_fn:
                    batch_predictions = [
                        normalize_fn(pred) for pred in batch_predictions
                    ]
                    batch_references = [normalize_fn(ref) for ref in batch_references]

                predictions.extend(batch_predictions)
                references.extend(batch_references)
                audio_paths.extend(batch_audio_paths)
                if batch_langs:
                    languages.extend(batch_langs)

            except Exception as e:
                logger.error(f"Error processing batch {i//batch_size}: {e}")
                logger.exception("Full traceback:")
                # Add empty predictions for failed batch
                predictions.extend([""] * len(batch))
                references.extend([sample[self.text_column] for sample in batch])
                audio_paths.extend(batch_audio_paths)
                if batch_langs:
                    languages.extend(batch_langs)

        end_time = time.time()
        total_time = end_time - start_time

        # Calculate metrics
        logger.info("Calculating metrics...")

        # Overall WER and CER
        overall_wer = wer(hypothesis=predictions, reference=references)
        overall_cer = cer(hypothesis=predictions, reference=references)

        # Per-sample metrics
        per_sample_wer = []
        per_sample_cer = []

        for pred, ref in zip(predictions, references):
            sample_wer = wer(hypothesis=pred, reference=ref)
            sample_cer = cer(hypothesis=pred, reference=ref)
            per_sample_wer.append(sample_wer)
            per_sample_cer.append(sample_cer)

        # Compile results
        results = {
            "model": self.model_card,
            "total_samples": total_samples,
            "total_time_seconds": total_time,
            "avg_time_per_sample": (
                total_time / total_samples if total_samples > 0 else 0
            ),
            "wer": overall_wer * 100,  # Convert to percentage
            "cer": overall_cer * 100,  # Convert to percentage
            "device": self.device,
        }

        # Create detailed results dataframe
        detailed_results = pd.DataFrame(
            {
                "audio_path": audio_paths,
                "reference": references,
                "prediction": predictions,
                "wer": per_sample_wer,
                "cer": per_sample_cer,
            }
        )

        if languages:
            detailed_results["language"] = languages

        logger.info(f"Evaluation completed!")
        logger.info(f"WER: {results['wer']:.2f}%")
        logger.info(f"CER: {results['cer']:.2f}%")
        logger.info(f"Total time: {results['total_time_seconds']:.2f}s")
        logger.info(f"Avg time per sample: {results['avg_time_per_sample']:.2f}s")

        return results, detailed_results

    def save_results(
        self,
        results: Dict,
        detailed_results: pd.DataFrame,
        output_dir: str,
        experiment_name: str = "evaluation",
    ):
        """
        Save evaluation results to disk.

        Args:
            results: Summary results dictionary
            detailed_results: Detailed per-sample results
            output_dir: Output directory
            experiment_name: Name for this evaluation experiment
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save summary results
        summary_path = output_path / f"{experiment_name}_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Summary results saved to: {summary_path}")

        # Save detailed results
        detailed_path = output_path / f"{experiment_name}_detailed.csv"
        detailed_results.to_csv(detailed_path, index=False)
        logger.info(f"Detailed results saved to: {detailed_path}")

        # Save detailed results as parquet for better performance with large files
        parquet_path = output_path / f"{experiment_name}_detailed.parquet"
        detailed_results.to_parquet(parquet_path, index=False)
        logger.info(f"Detailed results (parquet) saved to: {parquet_path}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Meta's OmniASR models on ASR datasets"
    )

    parser.add_argument(
        "--model-card",
        type=str,
        default="omniASR_LLM_7B",
        choices=[
            "omniASR_W2V_300M",
            "omniASR_W2V_1B",
            "omniASR_W2V_3B",
            "omniASR_W2V_7B",
            "omniASR_CTC_300M",
            "omniASR_CTC_1B",
            "omniASR_CTC_3B",
            "omniASR_CTC_7B",
            "omniASR_LLM_300M",
            "omniASR_LLM_1B",
            "omniASR_LLM_3B",
            "omniASR_LLM_7B",
            "omniASR_LLM_7B_ZS",
            "omniASR_LLM_7B_v2",
        ],
        help="OmniASR model card to use for evaluation",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use for inference (default: auto-detect)",
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        required=False,
        help="Hugging Face dataset name (e.g., 'username/dataset-name')",
    )

    parser.add_argument(
        "--local-dataset",
        type=str,
        required=False,
        help="Path to local dataset directory containing parquet files",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate on (default: 'test')",
    )

    parser.add_argument(
        "--audio-column",
        type=str,
        default="audio",
        help="Name of the audio column in the dataset",
    )

    parser.add_argument(
        "--text-column",
        type=str,
        default="normalized_text",
        help="Name of the reference text column in the dataset",
    )

    parser.add_argument(
        "--lang-column",
        type=str,
        default=None,
        help="Name of the language column (optional, for language conditioning)",
    )

    parser.add_argument(
        "--default-lang",
        type=str,
        default="ell_Grek",
        help="Default language code if lang_column not specified (default: 'ell_Grek' for Greek)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for inference (default: 8)",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate (default: all)",
    )

    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for large datasets",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save evaluation results",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="evaluation",
        help="Name for this evaluation experiment (default: 'evaluation')",
    )

    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_arguments()

    if not args.dataset_name and not args.local_dataset:
        raise ValueError("Either --dataset-name or --local-dataset must be provided")

    if args.dataset_name and args.local_dataset:
        raise ValueError("Provide either --dataset-name or --local-dataset, not both")

    logger.info(f"Initializing evaluator with model: {args.model_card}")
    evaluator = OmniASREvaluator(
        model_card=args.model_card,
        device=args.device,
    )

    if args.dataset_name:
        dataset = evaluator.load_dataset_from_hub(
            dataset_name=args.dataset_name,
            split=args.split,
            audio_column=args.audio_column,
            text_column=args.text_column,
            lang_column=args.lang_column,
            streaming=args.streaming,
            max_samples=args.max_samples,
        )
    else:
        dataset = evaluator.load_dataset_from_local(
            data_dir=args.local_dataset,
            split=args.split,
            audio_column=args.audio_column,
            text_column=args.text_column,
            lang_column=args.lang_column,
        )

        if args.max_samples:
            dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    # Run evaluation
    results, detailed_results = evaluator.evaluate_dataset(
        dataset=dataset,
        batch_size=args.batch_size,
        default_lang=args.default_lang,
    )

    evaluator.save_results(
        results=results,
        detailed_results=detailed_results,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
    )

    logger.info("Evaluation completed successfully!")

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Model: {results['model']}")
    print(f"Total samples: {results['total_samples']}")
    print(f"WER: {results['wer']:.2f}%")
    print(f"CER: {results['cer']:.2f}%")
    print(f"Total time: {results['total_time_seconds']:.2f}s")
    print(f"Avg time/sample: {results['avg_time_per_sample']:.2f}s")
    print("=" * 50)


if __name__ == "__main__":
    main()
