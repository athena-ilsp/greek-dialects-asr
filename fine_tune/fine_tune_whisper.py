"""
Fine-tune a Whisper model
https://colab.research.google.com/github/sanchit-gandhi/notebooks/blob/main/fine_tune_whisper.ipynb#scrollTo=-2zQwMfEOBJq
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Union

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    # it's important that this is set BEFORE pytorch/transformers are imported
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from dataclasses import dataclass
from typing import Any, Dict, List, Union

import librosa
import torch
from datasets import load_dataset
from jiwer import cer, wer
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)


class WhisperFineTuner:
    """class with helper scripts to allow fine-tuning of a wav2vec2 model"""

    def __init__(
        self,
        whisper_model,
        output_model_name,
        epochs,
        learning_rate,
        batch_size,
        max_steps,
        eval_steps,
        language="Greek",
    ):
        # do not set the specific cuda device here; use CUDA_VISIBLE_DEVICES instead
        self.device = torch.device("cpu" if (not torch.cuda.is_available()) else "cuda")
        print(f"Running script on {self.device}")

        if self.device != "cpu":
            # empty cache memory, I've encountered GPU mem issues due to fragmentation
            torch.cuda.empty_cache()

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_model)
        self.tokenizer = WhisperTokenizer.from_pretrained(
            whisper_model, language=language, task="transcribe"
        )

        self.model = WhisperForConditionalGeneration.from_pretrained(whisper_model)
        self.model.generation_config.language = language
        self.model.generation_config.task = "transcribe"
        # this was the legacy way of setting the language and task arguments
        self.model.generation_config.forced_decoder_ids = None

        self.processor = WhisperProcessor.from_pretrained(
            whisper_model, language=language, task="transcribe"
        )
        # initialize data collator
        self.data_collator = DataCollatorSpeechSeq2SeqWithPadding(
            processor=self.processor,
            decoder_start_token_id=self.model.config.decoder_start_token_id,
        )
        self.processor.save_pretrained(output_model_name)

        self.training_args = Seq2SeqTrainingArguments(
            output_dir=args.output_model,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=2,  # increase by 2x for every 2x decrease in batch size
            learning_rate=learning_rate,
            warmup_steps=500,  # int(0.1 * max_steps)
            max_steps=5000,
            gradient_checkpointing=False,
            fp16=True,  # set to False to save mem. Can only use with CUDA
            eval_strategy="steps",  # epoch?
            per_device_eval_batch_size=8,
            predict_with_generate=True,
            generation_max_length=225,
            save_steps=eval_steps,
            eval_steps=eval_steps,
            logging_steps=50,
            # report_to=["tensorboard"],
            load_best_model_at_end=True,
            metric_for_best_model="eval_wer",  # wer?
            greater_is_better=False,
            push_to_hub=False,
            seed=42,
            log_level="debug",
        )

    def prepare_dataset(self, batch, sampling_rate=16000):
        """prepares the input values and labels for training"""

        # Handle the nested audio dictionary structure
        if "audio" in batch:
            audio_data = batch["audio"]
            if isinstance(audio_data, dict):
                if "array" in audio_data:
                    audio_array = audio_data["array"]
                elif "path" in audio_data:
                    audio_array, _ = librosa.load(audio_data["path"], sr=sampling_rate)
                else:
                    raise ValueError("Audio data must contain either 'array' or 'path'")
            else:
                audio_array = audio_data
        elif "array" in batch:
            audio_array = batch["array"]
        elif "path" in batch:
            audio_array, _ = librosa.load(batch["path"], sr=sampling_rate)
        else:
            raise ValueError("Batch must contain 'audio', 'array', or 'path'")

        # Compute log-Mel input features
        input_features = self.feature_extractor(
            audio_array, sampling_rate=sampling_rate
        ).input_features[0]

        # Store as list, not tensor
        batch["input_features"] = (
            input_features.tolist()
            if hasattr(input_features, "tolist")
            else list(input_features)
        )

        # Handle text field
        if "normalized_text" in batch:
            text = batch["normalized_text"]
        elif "sentence" in batch:
            text = batch["sentence"]
        elif "raw_text" in batch:
            text = batch["raw_text"]
        else:
            raise ValueError("Batch must contain text field")

        # Encode target text to label ids - store as list
        batch["labels"] = self.tokenizer(text).input_ids

        return batch

    def compute_metrics(self, pred):
        """compute WER"""
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # replace -100 with the pad_token_id
        label_ids[label_ids == -100] = self.tokenizer.pad_token_id

        # we do not want to group tokens when computing the metrics
        pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = self.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer_result = wer(reference=label_str, hypothesis=pred_str)
        cer_result = cer(reference=label_str, hypothesis=pred_str)
        return {"wer": wer_result, "cer": cer_result}

    def train_model(self, training_set, eval_set):
        """start model training/fine-tuning"""
        trainer = Seq2SeqTrainer(
            args=self.training_args,
            model=self.model,
            train_dataset=training_set,
            eval_dataset=eval_set,
            data_collator=self.data_collator,
            compute_metrics=self.compute_metrics,
            processing_class=self.processor.feature_extractor,
        )
        trainer.train()

        # Save the final best model
        print(f"Saving final model to {self.training_args.output_dir}")
        trainer.save_model(self.training_args.output_dir)
        self.processor.save_pretrained(self.training_args.output_dir)

        print("Training complete! Model saved and ready for upload to Hugging Face.")


def parse_arguments():
    """helper script to parse command line arguments"""
    parser = argparse.ArgumentParser(
        "Script to fine-tune a wav2vec model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--whisper-model",
        help="The Whisper model that will be fine-tuned.",
        default="openai/whisper-medium",
    )
    parser.add_argument(
        "--output-model",
        required=True,
        help="The name of the resulting fine-tuned model",
    )
    parser.add_argument(
        "--word-delimiter-token",
        default="|",
        help="The token separating words in the model. The default is a pipe instead of "
        "a space to make it more visible",
    )
    parser.add_argument(
        "--dataset-name",
        help="Path to a local dataset or the name of a Hugging Face repository dataset. For local paths, provide the full path.",
        required=True,
    )
    parser.add_argument(
        "--no-cuda",
        help="Whether to use the CPU only",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--epochs",
        help="Number of training epochs",
        default=35,
        type=int,
    )
    parser.add_argument(
        "--learning-rate",
        "--lrate",
        help="Training learning rate",
        default=3e-4,
        type=float,
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size for processing files"
    )
    parser.add_argument("--max-steps", type=int, default=40000, help="max_steps")
    parser.add_argument(
        "--steps-eval", type=int, default=1000, help="Evaluation step interval"
    )

    return parser.parse_args()


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Make sure we create new tensors, not reuse existing ones
        batch["input_features"] = batch["input_features"].clone()

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


def load_huggingface_dataset(dataset_name, dataset_config=None):
    """
    Tries to load a Hugging Face dataset from a local path first,
    and if not available, falls back to loading from the Hugging Face Hub.

    Args:
        dataset_name (str): Name of the Hugging Face dataset.
        dataset_config (str, optional): Configuration name of the dataset (if applicable).

    Returns:
        dataset: Loaded Hugging Face dataset.
    """
    if os.path.isdir(dataset_name):
        dataset_dir_name = os.path.basename(dataset_name)
        # Attempt to load dataset from local path
        print(f"Loading dataset '{dataset_name}' from local path...")
        return load_dataset(dataset_dir_name)

    # If not found locally or no local path specified, load from Hugging Face hub
    try:
        print(f"Loading dataset '{dataset_name}' from Hugging Face Hub...")
        if dataset_config:
            return load_dataset(dataset_name, dataset_config)
        return load_dataset(dataset_name)
    except Exception as e:
        print(f"Error loading dataset '{dataset_name}': {e}")
        return None


if __name__ == "__main__":
    args = parse_arguments()

    # load datasets
    dataset = load_huggingface_dataset(args.dataset_name)
    print(dataset)

    training_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    ft_trainer = WhisperFineTuner(
        whisper_model=args.whisper_model,
        output_model_name=args.output_model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        eval_steps=args.steps_eval,
    )

    # Apply preprocessing
    training_dataset = training_dataset.map(
        ft_trainer.prepare_dataset,
        remove_columns=training_dataset.column_names,
        num_proc=4,  # Use multiple processes for faster preprocessing
    )
    eval_dataset = eval_dataset.map(
        ft_trainer.prepare_dataset, remove_columns=eval_dataset.column_names, num_proc=4
    )

    # start training
    ft_trainer.train_model(training_set=training_dataset, eval_set=eval_dataset)
