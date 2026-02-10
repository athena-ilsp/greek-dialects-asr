import argparse
import logging
import os
from pathlib import Path

import librosa
import pandas as pd
from asr_text_normalizer.normalizer import cfg, normalize_line, num2words_gr
from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import HfApi

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def collect_files_from_folders(
    corpus_path,
    text_suffix,
    duration_threshold,
    excluded_strings,
    preprocess,
    encoding,
    lang_code,
):
    """Collect audio and text file paths with their normalized text."""
    if preprocess:
        normalizer_config = cfg.NormalizeConfig(
            lang=lang_code,
            replace_characters=False,
            do_lowercase=True,
            remove_accents=False,
            lexicalize_dates_and_numbers=False,
            remove_punctuation=True,
        )

    audio_paths = Path(corpus_path).rglob(
        "*.[wWm][aAp][vV3]"
    )  # Find .wav or .mp3 files
    paths = []
    raw_texts = []
    normalized_ref = []
    speaker_ids = []

    for audio_fname in audio_paths:
        if excluded_strings and any(
            pattern in str(audio_fname) for pattern in excluded_strings
        ):
            logger.info(f"Skipping file due to excluded string: {audio_fname}")
            continue

        # Check duration threshold
        if duration_threshold:
            duration = librosa.get_duration(path=audio_fname)
            if duration > duration_threshold:
                logger.info(
                    f"Skipping file due to duration threshold ({audio_fname}, {duration}s)"
                )
                continue

        # Corresponding text file
        reference_fname = f"{os.path.splitext(audio_fname)[0]}.{text_suffix}"
        if os.path.isfile(reference_fname):
            with open(reference_fname, "r", encoding=encoding) as file:
                raw_text = file.read().replace("\n", " ")

            # Normalize text if needed
            if preprocess:
                normalized_text = normalize_line(
                    txt_str=raw_text, config=normalizer_config
                )
                normalized_text = num2words_gr.convert_sentence(normalized_text)
            else:
                normalized_text = raw_text

            if not normalized_text or normalized_text.strip() == "":
                logger.info(
                    f"Skipping file due to empty normalized text: {audio_fname}"
                )
                continue

            paths.append(audio_fname)
            raw_texts.append(raw_text)
            normalized_ref.append(normalized_text)

            # Extract speaker_id from the folder structure
            speaker_id = audio_fname.parts[-2].replace("_Data_Anonymization", "")
            speaker_ids.append(speaker_id)
        else:
            logger.warning(f"Missing reference file for audio: {audio_fname}")

    return paths, raw_texts, normalized_ref, speaker_ids


def create_hf_dataset(
    corpus_path,
    text_suffix,
    duration_threshold,
    excluded_strings,
    preprocess,
    encoding,
    lang_code,
):
    """Create Hugging Face dataset from audio-text pairs."""
    # Collect the audio and text data
    paths, raw_texts, normalized_ref, speaker_ids = collect_files_from_folders(
        corpus_path,
        text_suffix,
        duration_threshold,
        excluded_strings,
        preprocess,
        encoding,
        lang_code,
    )

    # Convert PosixPath objects to strings
    paths = [str(path) for path in paths]

    # Create a DataFrame
    df = pd.DataFrame(
        {"audio": paths, "raw_text": raw_texts, "normalized_text": normalized_ref}
    )
    df["speaker_id"] = speaker_ids

    # Create Hugging Face dataset from DataFrame
    dataset = Dataset.from_pandas(df)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    return dataset


def split_dataset(dataset, train_frac=0.8, eval_frac=0.1, test_frac=0.1, seed=42):
    """
    Split dataset into train, validation, and test sets.

    Supports:
      - explicit no-split: train=1.0 and eval/test=0.0  -> everything goes to "train"
      - near-equality/float noise with a small tolerance
      - validation-only or test-only when one of the fracs is 0
    """
    tol = 1e-9
    total = train_frac + eval_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Fractions must sum to 1.0 (got {total:.6f}). "
            f"train={train_frac}, eval={eval_frac}, test={test_frac}"
        )

    # No-split option: all data in train
    if abs(train_frac - 1.0) <= tol and abs(eval_frac) <= tol and abs(test_frac) <= tol:
        return DatasetDict({"train": dataset})

    # If train is 0, we can't use train_test_split the usual way
    if train_frac <= tol:
        # Everything goes into temp, then split between validation/test
        if eval_frac > tol and test_frac > tol:
            tmp = dataset.train_test_split(
                test_size=test_frac / (eval_frac + test_frac), seed=seed
            )
            return DatasetDict({"validation": tmp["train"], "test": tmp["test"]})
        elif eval_frac > tol:
            return DatasetDict({"validation": dataset})
        elif test_frac > tol:
            return DatasetDict({"test": dataset})
        else:
            raise ValueError("All fractions are 0. Nothing to split.")

    # Normal path: split train vs temp
    tmp = dataset.train_test_split(test_size=1 - train_frac, seed=seed)
    train_set = tmp["train"]
    rest = tmp["test"]

    # If no eval and no test, rest should be empty (but handle anyway)
    if eval_frac <= tol and test_frac <= tol:
        return DatasetDict({"train": train_set})

    # Only one of eval/test requested
    if eval_frac <= tol and test_frac > tol:
        return DatasetDict({"train": train_set, "test": rest})
    if test_frac <= tol and eval_frac > tol:
        return DatasetDict({"train": train_set, "validation": rest})

    # Both eval and test requested
    eval_test = rest.train_test_split(
        test_size=test_frac / (eval_frac + test_frac), seed=seed
    )
    return DatasetDict(
        {
            "train": train_set,
            "validation": eval_test["train"],
            "test": eval_test["test"],
        }
    )


def save_to_parquet(dataset_dict, output_dir):
    """Save dataset splits to Parquet files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save each split
    dataset_dict["train"].to_parquet(output_dir / "train.parquet")
    if "validation" in dataset_dict:
        dataset_dict["validation"].to_parquet(output_dir / "validation.parquet")
    if "test" in dataset_dict:
        dataset_dict["test"].to_parquet(output_dir / "test.parquet")

    logger.info(
        "Dataset splits saved to Parquet format successfully: "
        f"{', '.join(sorted(dataset_dict.keys()))}"
    )


def push_to_hf(dataset_dict, repo_name, output_dir):
    """Push dataset to Hugging Face Hub."""
    api = HfApi()

    # Check if repo exists, create if not
    try:
        api.repo_info(repo_id=repo_name, repo_type="dataset")
        logger.info(f"Repository {repo_name} exists. Will overwrite contents.")
    except Exception:
        logger.info(f"Repository {repo_name} does not exist. Creating new repository.")
        api.create_repo(repo_id=repo_name, repo_type="dataset", exist_ok=True)

    # Save local backup
    logger.info(f"Saving local backup to {output_dir}...")
    save_to_parquet(dataset_dict, output_dir)

    # Push directly using dataset's push_to_hub - this embeds audio properly
    logger.info(f"Pushing dataset to {repo_name}...")
    dataset_dict.push_to_hub(
        repo_id=repo_name, commit_message="Upload dataset with embedded audio"
    )

    logger.info(f"Dataset pushed to {repo_name} successfully.")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Create a Hugging Face dataset with audio and transcriptions"
    )

    # Required arguments
    parser.add_argument(
        "--corpus-dir",
        type=str,
        required=True,
        help="Path to the corpus directory containing audio and transcription files.",
    )

    # Optional arguments
    parser.add_argument(
        "--text-suffix",
        default="txt",
        type=str,
        help="Suffix for the text files (default: 'txt').",
    )
    parser.add_argument(
        "--duration-threshold",
        type=float,
        default=30,
        help="Maximum audio duration (in seconds) to include in the dataset.",
    )
    parser.add_argument(
        "--exclude-files",
        nargs="*",
        default=None,
        help="List of substrings to exclude from file names.",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Whether to preprocess text (normalize).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        type=str,
        help="Text file encoding (default: 'utf-8').",
    )
    parser.add_argument(
        "--lang-code",
        default="el",
        type=str,
        help="Language code for text preprocessing (default: 'el').",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.8,
        help="Fraction of data to use for training (default: 0.8).",
    )
    parser.add_argument(
        "--eval-fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for evaluation (default: 0.1).",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for testing (default: 0.1).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the split dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--push-to-hf",
        action="store_true",
        help="Whether to push the dataset to Hugging Face Hub.",
    )
    parser.add_argument(
        "--repo-name",
        type=str,
        required=False,
        help="Repository name on Hugging Face to push the dataset to.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # Log input parameters
    logger.info(f"Corpus directory: {args.corpus_dir}")
    logger.info(f"Text file suffix: {args.text_suffix}")
    logger.info(f"Duration threshold: {args.duration_threshold} seconds")
    logger.info(f"Text preprocessing: {'Enabled' if args.preprocess else 'Disabled'}")
    logger.info(f"Train split fraction: {args.train_fraction}")
    logger.info(f"Eval split fraction: {args.eval_fraction}")
    logger.info(f"Test split fraction: {args.test_fraction}")
    logger.info(f"Output directory: {args.output_dir}")

    # Create the Hugging Face dataset
    logger.info("Creating the Hugging Face dataset...")
    dataset = create_hf_dataset(
        args.corpus_dir,
        args.text_suffix,
        args.duration_threshold,
        args.exclude_files,
        args.preprocess,
        args.encoding,
        args.lang_code,
    )

    # Split the dataset into train, validation, and test sets
    logger.info("Splitting the dataset into train, validation, and test sets...")
    dataset_dict = split_dataset(
        dataset, args.train_fraction, args.eval_fraction, args.test_fraction, args.seed
    )

    # Save the dataset splits to disk
    logger.info("Saving the dataset splits to disk...")
    save_to_parquet(dataset_dict, args.output_dir)

    # Push to Hugging Face if requested
    if args.push_to_hf:
        if not args.repo_name:
            logger.error(
                "Repository name must be provided to push the dataset to Hugging Face."
            )
        else:
            logger.info(
                f"Pushing dataset to Hugging Face repository: {args.repo_name}..."
            )
            push_to_hf(dataset_dict, args.repo_name, args.output_dir)

    logger.info("Dataset creation and saving completed successfully.")
