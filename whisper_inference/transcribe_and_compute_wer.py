import argparse
import csv
import string

import numpy as np
import pandas as pd
import whisper
from asr_text_normalizer.normalizer import normalize_string
from datasets import load_dataset
from jiwer import cer, wer


def transcribe_with_whisper(model, audio_data, language):
    """transcribe audio using Whisper"""
    # If audio_data is a dict (from HF dataset), extract the array
    if isinstance(audio_data, dict):
        audio_array = audio_data["array"]
        # Convert to float32 if needed
        if audio_array.dtype != np.float32:
            audio_array = audio_array.astype(np.float32)
    else:
        # It's a file path
        audio_array = audio_data

    # Ensure float32 dtype
    if isinstance(audio_array, np.ndarray):
        audio_array = audio_array.astype(np.float32)

    result = model.transcribe(audio_array, language=language)
    return result["text"]


# Function to compute the WER (Word Error Rate) using JiWER
def compute_wer_and_cer(reference, hypothesis):
    if not reference:  # or not hypothesis:
        print(
            f"Empty string detected - Reference: '{reference}' (len={len(reference)}), Hypothesis: '{hypothesis}' (len={len(hypothesis)})"
        )
        # Return max error (1.0) for empty strings, or you could skip these samples
        return 1.0, 1.0
    word_error = wer(reference, hypothesis)
    character_error = cer(reference, hypothesis)
    return word_error, character_error


def remove_punctuation_and_lowercase(text):
    # Convert the string to lowercase
    lower_case_text = text.lower()
    # Create a translation table that maps each punctuation mark to None
    translator = str.maketrans("", "", string.punctuation)
    # Use the translate method to remove punctuation
    cleaned_text = lower_case_text.translate(translator)
    return cleaned_text


def normalize(text_str, lang_code=None):
    return normalize_string(
        txt=text_str,
        lang=lang_code,
        do_lowercase=True,
        remove_accents=False,
        lexicalize_dates_and_numbers=True if lang_code else False,
        remove_punctuation=True,
    )


def process_csv_and_compute_total_wer(model, csv_path, output_path, language):
    total_wer = 0
    total_cer = 0
    total_sentences = 0

    with open(csv_path, newline="", encoding="utf-8") as csvfile, open(
        output_path, "w", encoding="utf-8"
    ) as outfile:
        reader = csv.DictReader(csvfile)
        outfile.write("path,sentence,transcription,wer,cer\n")
        for row in reader:
            audio_path = row["path"]
            reference_sentence = row["sentence"]
            normalized_reference_sentence = normalize(
                reference_sentence, lang_code=language
            )
            transcription = transcribe_with_whisper(model, audio_path, language)
            normalized_transcription = normalize(transcription, lang_code=language)
            if normalized_transcription == "υπότιτλοι authorwave":
                normalized_transcription = ""

            wer, cer = compute_wer_and_cer(
                normalized_reference_sentence, normalized_transcription
            )
            outfile.write(
                f"{audio_path},{normalized_reference_sentence},{normalized_transcription},{wer},{cer}\n"
            )

            total_wer += wer
            total_cer += cer
            total_sentences += 1

    average_wer = total_wer / total_sentences if total_sentences > 0 else 0
    average_cer = total_cer / total_sentences if total_sentences > 0 else 0
    print(f"Total WER: {average_wer}; total CER: {average_cer}")


def process_hf_dataset_and_compute_total_wer(
    model, dataset_path, output_path, language, split="test"
):
    """Process HuggingFace dataset and compute WER/CER"""
    # Load local HuggingFace dataset
    if dataset_path.endswith(".parquet"):
        # Load from local parquet file
        df = pd.read_parquet(dataset_path)
        audio_paths = df["audio"]
        reference_sentences = df["normalized_text"].tolist()
    else:
        # Load from HuggingFace Hub
        dataset = load_dataset(dataset_path, split=split)
        audio_paths = dataset["audio"]
        reference_sentences = dataset["normalized_text"]

    total_wer = 0
    total_cer = 0
    total_sentences = 0

    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.write("path,sentence,transcription,wer,cer\n")
        for audio_path, reference_sentence in zip(audio_paths, reference_sentences):
            transcription = transcribe_with_whisper(
                model, audio_path["array"], language
            )
            normalized_transcription = normalize(transcription, lang_code=language)
            if normalized_transcription == "υπότιτλοι authorwave":
                normalized_transcription = ""
            wer, cer = compute_wer_and_cer(reference_sentence, normalized_transcription)
            outfile.write(
                f"{audio_path['path']},{reference_sentence},{normalized_transcription},{wer},{cer}\n"
            )

            total_wer += wer
            total_cer += cer
            total_sentences += 1

    average_wer = total_wer / total_sentences if total_sentences > 0 else 0
    average_cer = total_cer / total_sentences if total_sentences > 0 else 0
    print(f"Total WER: {average_wer*100:.2f}%; total CER: {average_cer*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transcribe WAV files using Whisper and compute WER"
    )
    parser.add_argument(
        "--dataset", type=str, help="Path to HF dataset or parquet file"
    )
    parser.add_argument(
        "--split", default="test", help="Dataset split to use (default: test)"
    )
    parser.add_argument(
        "--csv-dataset", type=str, help="Path to the .csv local test set"
    )
    parser.add_argument(
        "--whisper-model", default="large-v3", help="Whisper model name"
    )
    parser.add_argument(
        "--language", default="el", help="Whisper model language identification"
    )
    parser.add_argument(
        "--results", default="results_whisper.csv", help="Name of output file"
    )
    args = parser.parse_args()

    print(f"Loading {args.whisper_model}")
    whisper_model = whisper.load_model(args.whisper_model)

    if args.csv_dataset:
        print("Processing csv and transcribing audio...")
        process_csv_and_compute_total_wer(
            whisper_model, args.csv_dataset, args.results, args.language
        )
    else:
        process_hf_dataset_and_compute_total_wer(
            whisper_model, args.dataset, args.results, args.language, args.split
        )
