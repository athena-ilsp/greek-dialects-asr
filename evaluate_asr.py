import os
import argparse
import librosa
import torch
import csv
from pathlib import Path
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from jiwer import wer, cer 


def show_percentage(error_rate):
    return round(error_rate * 100, 2)

def compute_metrics(references, transcriptions, results_fname, audio_fnames=None):
        wer_result = wer(truth=references, hypothesis=transcriptions)
        print('Total WER:', show_percentage(wer_result))

        with open(results_fname, 'w', encoding='UTF8') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
            writer.writerow(["file_name", "reference", "transcription", "wer", "cer"]) # write header

            # WER per prediction
            for idx, (prediction, reference) in enumerate(zip(transcriptions, references), start=1):
                tmp_wer = show_percentage(wer(truth=reference, hypothesis=prediction))
                tmp_cer = show_percentage(cer(truth=reference, hypothesis=prediction))
                fname = audio_fnames[idx - 1] if audio_fnames is not None else ""
                print(f"{idx}) WER: {tmp_wer} and CER: {tmp_cer} {fname}")
                writer.writerow([fname, reference, prediction, tmp_wer, tmp_cer])

class TextToSpeechEvaluation:
    def __init__(self, model_name, use_attention_mask=True, use_cuda=False):
        """if os.path.isfile(model_name):
            # load local fine-tuned model
            self.model = Wav2Vec2ForCTC(*args)
            self.model.load_state_dict(torch.load(model_name))
            self.model.eval()
        else:"""

        # load one of the hugging face models
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device) 
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)

    def transcribe(self, speech_array):
        inputs = self.processor(
            [speech_array],
            sampling_rate=16_000,
            return_tensors="pt",
            padding=True,
        ) # .to("cuda")
        with torch.no_grad():
            logits = self.model(inputs.input_values, attention_mask=inputs.attention_mask if 'attention_mask' in inputs else None).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(predicted_ids), inputs.input_values

    def evaluate_dir(self, audio_dir, results_filename, fine_tune=False):
        # collect all fnames (assuming that .mp3 and .wav are the only allowed file types)
        audio_paths = Path(audio_dir).rglob('*.[wm][ap][v3]') # wav or mp3

        references = []
        transcriptions = []
        audio_files = []
        for audio_fname in audio_paths:
            reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
            if os.path.isfile(reference_fname):
                audio_files.append(audio_fname)
                speech_array, sampling_rate = librosa.load(audio_fname, sr=16000)
                current_transcript, input_values = self.transcribe(speech_array)
                transcriptions += current_transcript

                with open(reference_fname, 'r') as file:
                    references.append(file.read().replace('\n', ''))
                
                if fine_tune:
                    # encode labels
                    with self.processor.as_target_processor():
                        labels = self.processor(references[-1], return_tensors="pt").input_ids

                    # compute loss by passing labels
                    loss = self.model(input_values, labels=labels).loss
                    loss.backward()
            else:
                print(f"Missing reference file ({reference_fname}). Will exclude audio file ({audio_fname.name}) from the evaluation.") 
                # Alternatively, we can evaluate against an empty string: references.append('')

        if fine_tune:
            torch.save(self.model.state_dict(), 'xlsr_finetuned')

        compute_metrics(references, transcriptions, results_filename, audio_files)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to evaluate audio files using a transformer model')
    parser.add_argument('--audio_path', '-a', help='Path to audio files and their transcription', type=str, required=True)
    parser.add_argument('--model', '-m', help='Name of the transformer model', type=str, default="comodoro/wav2vec2-xls-r-300m-west-slavic-cv8")
    parser.add_argument('--fine-tune', '-ft', help='Whether to fine-tune the model', default=False, action='store_true')
    parser.add_argument('--results_fname', help='Name of csv file in which the evaluation results will be stored', default='results.csv')
    # alternative models:
    # 1. classla/wav2vec2-large-slavic-parlaspeech-hr: lowest CER
    # 2. classla/wav2vec2-large-slavic-parlaspeech-hr-lm: huge CER and WER on sample data
    # These do not use attention mask: (see transcribe(), if 'attention_mask' in inputs)
    # They're not really worth considering as they perform worse than parlaspeech-hr and wav2vec2-xls-r-300m-west-slavic-cv8
    # 3. facebook/wav2vec2-base-10k-voxpopuli-ft-sk
    # 4. facebook/wav2vec2-base-960h: generic wav2vec model (terrible for pomak)
    args = parser.parse_args()

    asr_eval = TextToSpeechEvaluation(model_name=args.model, use_cuda=False)
    asr_eval.evaluate_dir(audio_dir=args.audio_path, results_filename=args.results_fname, fine_tune=args.fine_tune)
