"""
Script to evaluate audio files using a transformer model
"""

import argparse
import csv
import os
from pathlib import Path

# it's important that this is imported BEFORE pytorch
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import librosa
import torch
from jiwer import cer, wer
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from text_normalizer import normalize_txt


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
    wer_result = wer(truth=references, hypothesis=transcriptions)
    print("Total WER:", show_percentage(wer_result))

    with open(results_fname, "w", encoding="UTF-8") as fhandler:
        writer = csv.writer(fhandler, quoting=csv.QUOTE_NONNUMERIC)
        # write header
        writer.writerow(["file_name", "reference", "transcription", "wer", "cer"])

        # WER per prediction
        for idx, (prediction, reference) in enumerate(
            zip(transcriptions, references), start=1
        ):
            tmp_wer = show_percentage(wer(truth=reference, hypothesis=prediction))
            tmp_cer = show_percentage(cer(truth=reference, hypothesis=prediction))
            fname = audio_fnames[idx - 1] if audio_fnames is not None else ""
            print(f"{idx}) WER: {tmp_wer} and CER: {tmp_cer} {fname}")
            writer.writerow([fname, reference, prediction, tmp_wer, tmp_cer])


class TextToSpeechEvaluation:
    """
    Class that loads a huggingface model, transcribes all files
    in a directory and evaluates them.
    """

    def __init__(self, model_name, use_cuda=False):
        """Load model and processor"""
        # load one of the hugging face models
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and use_cuda else "cpu"
        )
        local_model_name = model_name
        if os.path.isdir(local_model_name):
            suffix = [
                i for i in os.listdir(local_model_name) if i.startswith("checkpoint")
            ]
            if suffix:
                # if there are multiple, get the last checkpoint
                local_model_name = os.path.join(local_model_name, sorted(suffix)[-1])
                print("Using checkpoint:", local_model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(local_model_name).to(self.device)
        # the tokenizer configs, on the other hand, are not inside the checkpoint
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)

    def transcribe(self, speech_array):
        """transcribe an audio array"""
        inputs = self.processor(
            [speech_array], sampling_rate=16_000, return_tensors="pt"  # , padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(
                inputs.input_values,
                attention_mask=inputs.attention_mask
                if "attention_mask" in inputs
                else None,
            ).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(predicted_ids)

    def evaluate_dir(self, audio_dir, results_filename):
        """
        Collect all fnames from a dir (assuming that .mp3 and .wav are the only allowed file types)
        Transcribe them and compute the WER/CER metrics
        """
        audio_paths = Path(audio_dir).rglob("*.[wm][ap][v3]")  # wav or mp3

        references = []
        transcriptions = []
        audio_files = []
        for audio_fname in audio_paths:
            reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
            if os.path.isfile(reference_fname):
                audio_files.append(audio_fname)
                speech_array, _ = librosa.load(audio_fname, sr=16000)
                transcriptions += self.transcribe(speech_array)

                # normalize the reference file
                references.append(normalize_txt(reference_fname))
            else:
                print(
                    f"Missing reference file ({reference_fname}). Will exclude audio file \
                    ({audio_fname.name}) from the evaluation."
                )

        compute_metrics(references, transcriptions, results_filename, audio_files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to evaluate audio files using a transformer model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--audio-path",
        "-a",
        help="Path to audio files and their transcription",
        required=True,
    )
    parser.add_argument(
        "--model",
        "-m",
        help="Name of the transformer model",
        default="comodoro/wav2vec2-xls-r-300m-west-slavic-cv8",
    )
    parser.add_argument(
        "--no-cuda",
        help="Whether to use the CPU only",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--results-fname",
        help="Name of csv file in which the evaluation results will be stored",
        default="results.csv",
    )
    # alternative models:
    # 1. classla/wav2vec2-large-slavic-parlaspeech-hr: lowest CER
    # 2. classla/wav2vec2-large-slavic-parlaspeech-hr-lm: huge CER + WER on sample data
    # These do not use attention mask: (see transcribe(), if 'attention_mask' in inputs)
    # Not worth considering, they perform worse than #1 and wav2vec2-xls-r-300m-west-slavic-cv8
    # 3. facebook/wav2vec2-base-10k-voxpopuli-ft-sk
    # 4. facebook/wav2vec2-base-960h: generic wav2vec model (terrible for pomak)
    args = parser.parse_args()

    asr_eval = TextToSpeechEvaluation(model_name=args.model, use_cuda=not args.no_cuda)
    asr_eval.evaluate_dir(
        audio_dir=args.audio_path, results_filename=args.results_fname,
    )
