"""Speech-to-text basic script"""
import argparse
import os

import librosa
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor


def parse_arguments():
    """helper script to parse arguments"""
    parser = argparse.ArgumentParser(
        description="Generate a text output from a .wav file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="voidful/wav2vec2-xlsr-multilingual-56",
        help="A hugging face pre-trained model (local or remote)."
        "If you don't know which one to choose, look for the "
        "language family or a related language here: "
        "https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=downloads "
        "The default is a multilingual model trained on 56 languages.",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        default=False,
        help="Use this flag to run on CPUs only, even if a GPU is available",
    )
    parser.add_argument(
        "--sample-rate", "-sr", default=16000, help="The wav audio file sample rate"
    )
    parser.add_argument(
        "--wav",
        type=str,
        help="the audio file that will be aligned",
    )
    parser.add_argument(
        "--include-time-offsets",
        help="Use this flag to obtain the time offset of each audio file.",
        default=False,
        action="store_true",
    )
    return parser.parse_args()


class SpeechToText:
    """
    Class that loads a huggingface model and transcribes a file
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
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(local_model_name)

    def transcribe(self, speech_array, include_time_offsets):
        """transcribe an audio array
        @speech_array: a speech array, loaded using librosa
        @include_time_offsets: whether to include time offsets for each word token"""
        inputs = self.processor(
            [speech_array], sampling_rate=16_000, return_tensors="pt"  # , padding=True
        ).to(self.device)
        with torch.no_grad():
            try:
                logits = self.model(
                    inputs.input_values,
                    attention_mask=inputs.attention_mask
                    if "attention_mask" in inputs
                    else None,
                ).logits
            except RuntimeError as error:
                torch.cuda.empty_cache()
                # we get CUDA mem error for these large audio files, skip them for now
                return (
                    None,
                    f"Error: {error}. Re-run on the CPU using the `--no-cuda` argument.",
                )

        predicted_ids = torch.argmax(logits, dim=-1)
        # You can even obtain the character offsets for phone alignment
        # if you repeat the time conversion process for char_offsets
        outputs = self.processor.batch_decode(
            predicted_ids,
            output_word_offsets=include_time_offsets,
            output_char_offsets=False,
        )
        if include_time_offsets:
            transcription = outputs.text[0]
            # retrieve word stamps (analogous commands for `output_char_offsets`)
            # outputs = tokenizer.decode(pred_ids, output_word_offsets=True)
            # compute `time_offset` in seconds as product of downsampling ratio and sampling_rate
            time_offset = (
                self.model.config.inputs_to_logits_ratio
                / self.feature_extractor.sampling_rate
            )
            word_offsets = [
                {
                    "word": d["word"],
                    "start_time": round(d["start_offset"] * time_offset, 2),
                    "end_time": round(d["end_offset"] * time_offset, 2),
                }
                for d in outputs.word_offsets[0]
            ]
            return transcription, word_offsets
        transcription = outputs[0]
        return transcription


if __name__ == "__main__":
    args = parse_arguments()

    asr_service = SpeechToText(model_name=args.model_name, use_cuda=not args.no_cuda)

    speech_array, _ = librosa.load(args.wav, sr=args.sample_rate)

    transcriptions = asr_service.transcribe(
        speech_array, include_time_offsets=args.include_time_offsets
    )
    print(transcriptions)
