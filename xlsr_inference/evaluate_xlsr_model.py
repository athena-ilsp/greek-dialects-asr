"""
Script to evaluate audio files using a wav2vec2 model
"""

import argparse
import csv
import os
import re
import sys
import warnings
from pathlib import Path

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    # it's important that this is set BEFORE pytorch/transformers are imported
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import librosa
import torch
from asr_text_normalizer.normalizer import cfg, normalize_txt
from datasets import load_dataset
from jiwer import cer, wer
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


def show_percentage(error_rate, dec_point=2):
    """Helper function that rounds up the WER, CER percentages"""
    return round(error_rate * 100, dec_point)


def compute_metrics(references, transcriptions, results_fname, audio_fnames=None):
    """Computes WER and CER metrics given a reference (ground truth)
    and a transcription (prediction)
    @references: ground truth list
    @transcriptions: predictions list
    @results_fname: csv file in which the resutls will be saved
    @audio_fnames: a list with the corresponding audio file names."""
    # Filter out empty references and their corresponding transcriptions
    filtered_references = []
    filtered_transcriptions = []
    filtered_fnames = []
    
    for idx, (ref, trans) in enumerate(zip(references, transcriptions)):
        if ref and ref.strip():  # Only keep non-empty references
            filtered_references.append(ref)
            filtered_transcriptions.append(trans)
            if audio_fnames:
                filtered_fnames.append(audio_fnames[idx])
            else:
                filtered_fnames.append("")
    
    num_skipped = len(references) - len(filtered_references)
    if num_skipped > 0:
        print(f"Skipped {num_skipped} examples with empty references")
    
    if not filtered_references:
        print("Warning: No valid (non-empty) references found!")
        return

    wer_result = wer(reference=filtered_references, hypothesis=filtered_transcriptions)
    cer_result = cer(reference=filtered_references, hypothesis=filtered_transcriptions)
    print(
        "Total WER:",
        show_percentage(wer_result),
        "Total CER:",
        show_percentage(cer_result),
    )

    with open(results_fname, "w", encoding="UTF-8") as fhandler:
        writer = csv.writer(fhandler, quoting=csv.QUOTE_NONNUMERIC)
        # write header
        writer.writerow(["file_name", "reference", "transcription", "wer", "cer"])

        # WER per prediction
        for idx, (prediction, reference) in enumerate(
            zip(transcriptions, references), start=1
        ):
            tmp_wer = show_percentage(wer(reference=reference, hypothesis=prediction))
            tmp_cer = show_percentage(cer(reference=reference, hypothesis=prediction))
            fname = audio_fnames[idx - 1] if audio_fnames is not None else ""
            writer.writerow([fname, reference, prediction, tmp_wer, tmp_cer])


def sorted_alphanumerically(lst):
    """Sort in an alphanumeric manner. Otherwise checkpoint-9925
    will be considered more recent than checkpoint-11910"""

    def convert(text):
        return int(text) if text.isdigit() else text

    alphanum_key = lambda key: [convert(c) for c in re.split("([0-9]+)", key)]
    return sorted(lst, key=alphanum_key)


def file_to_list(filename, encoding="utf-8"):
    """Helper script to load a file into a list"""
    with open(filename, "r", encoding=encoding) as f_in:
        # strip lines and ignore empty ones
        return list(filter(None, (line.rstrip() for line in f_in)))


class SpeechToTextEvaluation:
    """
    Class that loads an XLS-R model, transcribes all files
    in a directory and evaluates them.
    """

    def __init__(self, model_name, model_checkpoint=None, use_cuda=True):
        """Load model and processor"""
        # load one of the huggingface models
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and use_cuda else "cpu"
        )
        print(f"Running script on {self.device}")
        local_model_name = model_name
        if os.path.isdir(local_model_name):
            suffix = [
                i for i in os.listdir(local_model_name) if i.startswith("checkpoint")
            ]
            if suffix:
                if model_checkpoint:
                    # get the specific checkpoint that was specified
                    suffix_id = [ch for ch in suffix if model_checkpoint in ch][0]
                else:  # if it wasn't specified, just get the latest
                    suffix_id = sorted_alphanumerically(suffix)[-1]
                # if there are multiple, get the last checkpoint
                local_model_name = os.path.join(local_model_name, suffix_id)
                print("Using checkpoint:", local_model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(local_model_name).to(self.device)
        # the tokenizer configs, on the other hand, are not inside the checkpoint
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)

    def transcribe(self, speech_array):
        """transcribe an audio array"""
        inputs = self.processor(
            [speech_array],
            sampling_rate=16_000,
            return_tensors="pt",  # padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(
                inputs.input_values,
                attention_mask=(
                    inputs.attention_mask if "attention_mask" in inputs else None
                ),
            ).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(predicted_ids)

    def evaluate_dir(
        self, audio_dir, results_filename, text_encoding, lang_code, normalize_files
    ):
        """
        Collect all fnames from a dir (assuming that .mp3 and .wav are the only allowed file types)
        Transcribe them and compute the WER/CER metrics
        """
        audio_paths = Path(audio_dir).rglob("*.[wm][ap][v3]")  # wav or mp3

        references = []
        transcriptions = []
        audio_files = []
        if normalize_files:
            normalizer_config = cfg.NormalizeConfig(
                lang=lang_code,
                replace_characters=False,
                do_lowercase=True,
                remove_accents=False,
                lexicalize_dates_and_numbers=True,
                remove_punctuation=True,
            )
        for audio_fname in audio_paths:
            reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
            if os.path.isfile(reference_fname):
                audio_files.append(audio_fname)
                speech_array, _ = librosa.load(audio_fname, sr=16000)
                transcriptions += self.transcribe(speech_array)
                if normalize_files:
                    # normalize the reference file. The lang code is important only
                    # if you want to convert numbers into words
                    transcript = normalize_txt(
                        txt_path=reference_fname,
                        encoding=text_encoding,
                        config=normalizer_config,
                        nj=1,
                        out_file=None,
                    )
                else:
                    transcript = file_to_list(reference_fname)
                references.append(" ".join(transcript))
            else:
                print(
                    f"Missing reference file ({reference_fname}). Will exclude audio file "
                    f"({audio_fname.name}) from the evaluation."
                )

        compute_metrics(references, transcriptions, results_filename, audio_files)

    def evaluate_dataset_csv(self, dataset_name, results_filename):
        """
        Load a CSV dataset containing paths to audio files and their normalized reference
        Transcribe them and compute the WER/CER metrics
        """
        # load the test set in the following manner, otherwise it'll be regarded a training split
        data_file = {"test": dataset_name}
        dataset = load_dataset("csv", data_files=data_file)["test"]

        transcriptions = []
        for audio_fname in dataset["path"]:
            speech_array, _ = librosa.load(audio_fname, sr=16000)
            transcriptions += self.transcribe(speech_array)

        compute_metrics(
            references=dataset["sentence"],
            transcriptions=transcriptions,
            results_fname=results_filename,
            audio_fnames=dataset["path"],
        )

    def evaluate_hf_dataset(
        self, 
        dataset_name, 
        results_filename, 
        split="test",
        audio_column="audio",
        text_column="normalized_text"
    ):
        """
        Load a Hugging Face dataset and evaluate it
        
        Args:
            dataset_name: Name of HF dataset or local path
            results_filename: Where to save results CSV
            split: Which split to evaluate (default: "test")
            audio_column: Name of the audio column (default: "audio")
            text_column: Name of the text column (default: "normalized_text")
        """
        print(f"Loading dataset '{dataset_name}' split '{split}'...")
        
        # Try to load from HF Hub or local path
        if os.path.isdir(dataset_name):
            dataset = load_dataset(dataset_name, split=split)
        else:
            dataset = load_dataset(dataset_name, split=split)
        
        print(f"Dataset loaded. Total examples: {len(dataset)}")
        print(f"Dataset columns: {dataset.column_names}")
        
        # Verify columns exist
        if audio_column not in dataset.column_names:
            raise ValueError(
                f"Audio column '{audio_column}' not found. Available columns: {dataset.column_names}"
            )
        if text_column not in dataset.column_names:
            # Try alternative text column names
            text_alternatives = ["sentence", "text", "raw_text", "transcription"]
            for alt in text_alternatives:
                if alt in dataset.column_names:
                    print(f"Using '{alt}' as text column instead of '{text_column}'")
                    text_column = alt
                    break
            else:
                raise ValueError(
                    f"Text column '{text_column}' not found. Available columns: {dataset.column_names}"
                )
        
        references = []
        transcriptions = []
        audio_fnames = []
        
        print("Transcribing audio files...")
        for idx, example in enumerate(dataset):
            if idx % 10 == 0:
                print(f"Processing example {idx + 1}/{len(dataset)}...")
            
            # Get audio data
            audio = example[audio_column]
            
            # Handle different audio formats
            if isinstance(audio, dict):
                # If audio is already loaded with array
                if "array" in audio:
                    speech_array = audio["array"]
                # If we need to load from path
                elif "path" in audio:
                    speech_array, _ = librosa.load(audio["path"], sr=16000)
                else:
                    raise ValueError("Audio dict must contain 'array' or 'path'")
            else:
                # Audio might be a path string
                speech_array, _ = librosa.load(audio, sr=16000)
            
            # Transcribe
            transcriptions += self.transcribe(speech_array)
            
            # Get reference text
            references.append(example[text_column])
            
            # Get filename for reporting
            if isinstance(audio, dict) and "path" in audio:
                audio_fnames.append(audio["path"])
            elif isinstance(audio, str):
                audio_fnames.append(audio)
            else:
                audio_fnames.append(f"example_{idx}")
        
        print("\nComputing metrics...")
        compute_metrics(
            references=references,
            transcriptions=transcriptions,
            results_fname=results_filename,
            audio_fnames=audio_fnames,
        )


def parse_arguments():
    """Parse CLI arguments"""
    parser = argparse.ArgumentParser(
        description="Script to evaluate audio files using a transformer model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--audio-path",
        "-a",
        help="Path to audio files and their transcription. Use this option "
        "if you have a folder you want to evaluate.",
    )
    parser.add_argument(
        "--dataset-csv",
        help="Path to a CSV file containing 'path' and 'sentence' columns.",
    )
    parser.add_argument(
        "--dataset-hf",
        help="Name of a Hugging Face dataset (e.g., 'your-username/dataset-name') or local path.",
    )
    parser.add_argument(
        "--split",
        help="Which split to evaluate for HF datasets (default: test)",
        default="test",
    )
    parser.add_argument(
        "--audio-column",
        help="Name of the audio column in HF dataset (default: audio)",
        default="audio",
    )
    parser.add_argument(
        "--text-column",
        help="Name of the text column in HF dataset (default: normalized_text)",
        default="normalized_text",
    )
    parser.add_argument(
        "--model-name",
        "-m",
        required=True,
        help="An XLS-R pre-trained model (local or on hugging face).",
    )
    parser.add_argument(
        "--checkpoint-id",
        help="In case you use a local model and there are several model checkpoints, "
        "you can specify which one to use. If left empty, the latest checkpoint will be used.",
        default=None,
    )
    parser.add_argument(
        "--no-cuda",
        help="Use this flag if you want to evaluate on CPU only",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--results-fname",
        help="Name of csv file in which the evaluation results will be stored",
        default="results.csv",
    )
    parser.add_argument(
        "--preprocess",
        dest="preprocess",
        action="store_true",
        default=False,
        help="Use this flag if the transcript is *not* normalized and needs to be processed.",
    )
    parser.add_argument(
        "--encoding",
        help="Reference text encoding (only for --audio-path).",
        default="utf-8",
    )
    parser.add_argument(
        "--lang-code",
        help="Two-letter language code for text normalization (only for --audio-path with --preprocess).",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_arguments()

    asr_eval = SpeechToTextEvaluation(
        model_name=args.model_name,
        model_checkpoint=args.checkpoint_id,
        use_cuda=not args.no_cuda,
    )
    
    # Check that at least one input method is provided
    if not (args.audio_path or args.dataset_csv or args.dataset_hf):
        sys.exit(
            "You need to provide one of: --audio-path, --dataset-csv, or --dataset-hf"
        )
    
    if args.preprocess and not args.lang_code:
        warnings.warn(
            message="You have not provided a language code; the numbers will not be pre-processed."
        )

    # Evaluate based on input type
    if args.audio_path:
        asr_eval.evaluate_dir(
            audio_dir=args.audio_path,
            results_filename=args.results_fname,
            text_encoding=args.encoding,
            lang_code=args.lang_code,
            normalize_files=args.preprocess,
        )
    elif args.dataset_csv:
        asr_eval.evaluate_dataset_csv(
            dataset_name=args.dataset_csv, 
            results_filename=args.results_fname
        )
    elif args.dataset_hf:
        asr_eval.evaluate_hf_dataset(
            dataset_name=args.dataset_hf,
            results_filename=args.results_fname,
            split=args.split,
            audio_column=args.audio_column,
            text_column=args.text_column,
        )