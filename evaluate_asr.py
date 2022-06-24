import os
import argparse
import librosa
import torch
from pathlib import Path
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from jiwer import wer, cer 


def compute_metrics(references, total_predictions, audio_fnames=None):
    wer_result = wer(truth=references, hypothesis=total_predictions)
    print('Total WER:', wer_result)

    # WER per prediction
    for idx, (prediction, reference) in enumerate(zip(total_predictions, references), start=1):
        tmp_wer = wer(truth=reference, hypothesis=prediction)
        tmp_cer = cer(truth=reference, hypothesis=prediction)
        fname = f"[{audio_fnames[idx - 1]}]" if audio_fnames is not None else ""
        print(f"{idx}) WER: {tmp_wer} and CER: {tmp_cer} {fname}")

def evaluate_dir(audio_dir, model_name):
    # collect all fnames (assuming that .mp3 and .wav are the only allowed file types)
    audio_paths = Path(audio_dir).rglob('*.[wm][ap][v3]') # wav or mp3

    speech_arrays = []
    references = []
    audio_files = []
    for audio_fname in audio_paths:
        reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
        if os.path.isfile(reference_fname):
            speech_array, sampling_rate = librosa.load(audio_fname, sr=16_000)
            speech_arrays.append(speech_array)
            audio_files.append(audio_fname)

            with open(reference_fname, 'r') as file:
               references.append(file.read().replace('\n', ''))
        else:
            print(f"Missing reference file ({reference_fname}). Will exclude audio file ({audio_fname.name}) from the evaluation.") 
            # Alternatively, we can evaluate against an empty string: references.append('')

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    # model.to("cuda")

    total_predictions = []
    for speech_array in speech_arrays:
        inputs = processor(
            [speech_array],
            sampling_rate=16_000,
            return_tensors="pt",
            padding=True,
        )  # .to("cuda")
        with torch.no_grad():
            logits = model(inputs.input_values, attention_mask=inputs.attention_mask).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        predictions = processor.batch_decode(predicted_ids)
        total_predictions += predictions

    compute_metrics(references, total_predictions, audio_files)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to evaluate audio files using a transformer model')
    parser.add_argument('--audio_path', '-a', help='Path to audio files and their transcription', type=str, required=True)
    parser.add_argument('--model', '-m', help='Name of the transformer model', type=str, default="comodoro/wav2vec2-xls-r-300m-west-slavic-cv8")
    # alternative models: "facebook/wav2vec2-base-10k-voxpopuli-ft-sk"
    args = parser.parse_args()
    evaluate_dir(audio_dir=args.audio_path, model_name=args.model)

