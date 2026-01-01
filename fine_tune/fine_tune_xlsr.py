"""
Fine-tune a wav2vec model on custom data.
This script is based on the following two tutorials:
- https://colab.research.google.com/github/patrickvonplaten/notebooks/blob/master/Fine_Tune_XLSR_Wav2Vec2_on_Turkish_ASR_with_%F0%9F%A4%97_Transformers.ipynb
- https://huggingface.co/comodoro/wav2vec2-xls-r-300m-west-slavic-cv8/tree/main
"""

import argparse
import itertools
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from git import Repo

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import librosa
import numpy as np
import torch
from datasets import load_dataset
from jiwer import cer, wer
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

# Default models for different language families
DEFAULT_MODEL_PER_LANG_FAMILY = {
    "slavic": "comodoro/wav2vec2-xls-r-300m-west-slavic-cv8",
    "latin": "facebook/wav2vec2-large-romance-voxpopuli-v2",
    "baltic": "facebook/wav2vec2-large-baltic-voxpopuli-v2",
    "arabic": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "cyrillic": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
    "greek": "jonatasgrosman/wav2vec2-large-xlsr-53-greek",
}


class Wav2VecFineTuner:
    """Class with helper scripts to allow fine-tuning of a wav2vec2 model"""

    def __init__(
        self,
        vocab_json_file,
        word_delimiter_token,
        pretrained_model,
        output_model_name,
        no_cuda,
        epochs,
        learning_rate,
        batch_size,
        mask_time_prob,
        max_steps,
        eval_steps,
        keep_lm=False,
    ):
        tokenizer = Wav2Vec2CTCTokenizer(
            vocab_json_file,
            unk_token="[UNK]",
            pad_token="[PAD]",
            word_delimiter_token=word_delimiter_token,
        )

        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
        )

        self.processor = Wav2Vec2Processor(
            feature_extractor=feature_extractor, tokenizer=tokenizer
        )
        self.processor.save_pretrained(os.path.basename(output_model_name))

        self.device = torch.device(
            "cpu" if (no_cuda or not torch.cuda.is_available()) else "cuda"
        )
        print(f"Running script on {self.device}")
        if self.device != "cpu":
            torch.cuda.empty_cache()

        if keep_lm:
            # Load the model as is, the LM won't be affected
            self.model = Wav2Vec2ForCTC.from_pretrained(
                pretrained_model,
                attention_dropout=0.1,
                hidden_dropout=0.1,
                feat_proj_dropout=0.0,
                mask_time_prob=mask_time_prob,
                layerdrop=0.1,
                ctc_loss_reduction="mean",
                ctc_zero_infinity=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            ).to(self.device)
        else:
            # Get local model path
            if not pretrained_model.startswith("/"):
                local_pretrained = os.path.basename(os.path.normpath(pretrained_model))
            else:
                local_pretrained = pretrained_model

            # Check if model exists locally; download if not
            check_model_exists_locally(pretrained_model, local_pretrained)

            if os.path.exists(f"{local_pretrained}/pytorch_model.bin"):
                state_dict = torch.load(
                    f"{local_pretrained}/pytorch_model.bin", map_location="cpu"
                )
                # Remove old LM head to initialize a new one for new vocabulary
                if "lm_head.weight" in state_dict:
                    state_dict.pop("lm_head.weight")
                if "lm_head.bias" in state_dict:
                    state_dict.pop("lm_head.bias")

                self.model = Wav2Vec2ForCTC.from_pretrained(
                    local_pretrained,
                    attention_dropout=0.1,
                    hidden_dropout=0.1,
                    feat_proj_dropout=0.0,
                    mask_time_prob=mask_time_prob,
                    layerdrop=0.1,
                    ctc_loss_reduction="mean",
                    ctc_zero_infinity=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    state_dict=state_dict,
                    vocab_size=len(self.processor.tokenizer),
                ).to(self.device)
                del state_dict
            else:
                self.model = Wav2Vec2ForCTC.from_pretrained(
                    local_pretrained,
                    attention_dropout=0.1,
                    hidden_dropout=0.1,
                    feat_proj_dropout=0.0,
                    mask_time_prob=mask_time_prob,
                    layerdrop=0.1,
                    ctc_loss_reduction="mean",
                    ctc_zero_infinity=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    vocab_size=len(self.processor.tokenizer),
                ).to(self.device)

        self.model.freeze_feature_encoder()
        self.model.gradient_checkpointing_enable()

        # Set training params
        self.training_args = TrainingArguments(
            output_dir=output_model_name,
            group_by_length=True,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=2,
            save_total_limit=2,
            no_cuda=no_cuda,
            fp16=False,
            evaluation_strategy="epoch",
            load_best_model_at_end=True,
            save_strategy="epoch",
            num_train_epochs=epochs,
            warmup_steps=int(0.1 * max_steps),
            logging_steps=50,
            learning_rate=learning_rate,
            optim="adamw_torch",
            log_level="debug",
            seed=42,
            metric_for_best_model="eval_wer",
            greater_is_better=False,
        )

    def prepare_dataset(self, batch, sampling_rate=16000):
        """Prepares the input values and labels for training"""
        # Handle different audio input formats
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

        batch["input_values"] = self.processor(
            audio_array, sampling_rate=sampling_rate
        ).input_values[0]

        # Handle text field
        if "normalized_text" in batch:
            text = batch["normalized_text"]
        elif "sentence" in batch:
            text = batch["sentence"]
        elif "text" in batch:
            text = batch["text"]
        else:
            raise ValueError("Batch must contain text field")

        with self.processor.as_target_processor():
            batch["labels"] = self.processor(text).input_ids

        return batch

    def compute_metrics(self, pred):
        """Compute WER and CER"""
        pred_logits = pred.predictions
        pred_ids = np.argmax(pred_logits, axis=-1)

        pred.label_ids[pred.label_ids == -100] = self.processor.tokenizer.pad_token_id

        pred_str = self.processor.batch_decode(pred_ids)
        label_str = self.processor.batch_decode(pred.label_ids, group_tokens=False)

        wer_result = wer(reference=label_str, hypothesis=pred_str)
        cer_result = cer(reference=label_str, hypothesis=pred_str)
        return {"wer": wer_result, "cer": cer_result}

    def train_model(self, training_set, eval_set, use_padding=True):
        """Start model training/fine-tuning"""
        trainer = Trainer(
            model=self.model,
            data_collator=DataCollatorCTCWithPadding(
                processor=self.processor, padding=use_padding
            ),
            args=self.training_args,
            compute_metrics=self.compute_metrics,
            train_dataset=training_set,
            eval_dataset=eval_set,
            tokenizer=self.processor.feature_extractor,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
        )
        trainer.train()

        # Save final model
        print(f"Saving final model to {self.training_args.output_dir}")
        trainer.save_model(self.training_args.output_dir)
        self.processor.save_pretrained(self.training_args.output_dir)
        print("Training complete!")


@dataclass
class DataCollatorCTCWithPadding:
    """Data collator that will dynamically pad the inputs received"""

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    max_length_labels: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    pad_to_multiple_of_labels: Optional[int] = None

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [
            {"input_values": feature["input_values"]} for feature in features
        ]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        # Use text parameter instead of as_target_processor
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            padding=self.padding,
            max_length=self.max_length_labels,
            pad_to_multiple_of=self.pad_to_multiple_of_labels,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels
        return batch


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        "Script to fine-tune a wav2vec model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--pretrained-model",
        help="HuggingFace wav2vec2 model that will be fine-tuned",
    )
    parser.add_argument(
        "--lang-family",
        type=str,
        help="Language family for automatic model selection. "
        f"Options: {list(DEFAULT_MODEL_PER_LANG_FAMILY.keys())}",
    )
    parser.add_argument(
        "--output-model",
        required=True,
        help="Name of the resulting fine-tuned model",
    )
    parser.add_argument(
        "--word-delimiter-token",
        default="|",
        help="Token separating words in the model",
    )
    parser.add_argument(
        "--dataset-name",
        help="Path to HuggingFace dataset or local dataset directory",
        required=True,
    )
    parser.add_argument(
        "--dataset-split-train",
        default="train",
        help="Name of the training split (default: train)",
    )
    parser.add_argument(
        "--dataset-split-eval",
        default="validation",
        help="Name of the evaluation split (default: validation)",
    )
    parser.add_argument(
        "--csv-train",
        help="Alternative: CSV file for training (with 'path' and 'sentence' columns)",
    )
    parser.add_argument(
        "--csv-eval",
        help="Alternative: CSV file for evaluation (with 'path' and 'sentence' columns)",
    )
    parser.add_argument(
        "--no-cuda",
        help="Use CPU only",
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
        help="Training learning rate",
        default=3e-4,
        type=float,
    )
    parser.add_argument(
        "--keep-lm",
        help="Keep the pretrained model's Language Model",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for processing files",
    )
    parser.add_argument(
        "--mask-time-prob",
        type=float,
        default=0.05,
        help="Mask time probability",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40000,
        help="Maximum training steps",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=1000,
        help="Evaluation step interval",
    )

    return parser.parse_args()


def create_vocab_dict(references, word_delimiter, vocab_fname):
    """Create vocab.json file from reference texts"""
    alphabet_characters = list(itertools.chain(*list(references)))
    sorted_labels = [
        x for x in sorted(set(alphabet_characters)) if x not in [" ", word_delimiter]
    ]
    sorted_labels.insert(0, word_delimiter)
    vocab_dict = {c: i for i, c in enumerate(sorted_labels)}
    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)

    with open(vocab_fname, "w", encoding="utf-8") as vocab_file:
        json.dump(vocab_dict, vocab_file)


def get_model_name(model_name, language_family):
    """Get model name from either direct specification or language family"""
    if not (model_name or language_family):
        sys.exit("Please provide --pretrained-model or --lang-family")

    if language_family and not model_name:
        model_name = DEFAULT_MODEL_PER_LANG_FAMILY.get(
            language_family, "facebook/wav2vec2-xls-r-300m"
        )
    print(f"Using model: {model_name}")
    return model_name


def check_model_exists_locally(pretrained_model, local_pretrained=None):
    """Ensure pre-trained model exists locally; download if not"""
    if not local_pretrained:
        local_pretrained = os.path.basename(os.path.normpath(pretrained_model))

    if not os.path.isfile(f"{local_pretrained}/config.json"):
        print(
            f"Pre-trained model not found locally. Downloading from: "
            f"https://huggingface.co/{pretrained_model}"
        )
        Repo.clone_from(f"https://huggingface.co/{pretrained_model}", local_pretrained)
        print("Downloaded successfully.")


def load_huggingface_dataset(dataset_name, dataset_config=None):
    """Load HuggingFace dataset from local path or Hub"""
    if os.path.isdir(dataset_name):
        print(f"Loading dataset from local path: {dataset_name}")
        return load_dataset(dataset_name)

    try:
        print(f"Loading dataset from Hugging Face Hub: {dataset_name}")
        if dataset_config:
            return load_dataset(dataset_name, dataset_config)
        return load_dataset(dataset_name)
    except Exception as e:
        print(f"Error loading dataset '{dataset_name}': {e}")
        return None


if __name__ == "__main__":
    args = parse_arguments()

    # Load datasets - either from HF dataset or CSV files
    if args.csv_train and args.csv_eval:
        print("Loading datasets from CSV files...")
        data_files = {"train": args.csv_train, "eval": args.csv_eval}
        dataset = load_dataset("csv", data_files=data_files)
        training_dataset = dataset["train"]
        eval_dataset = dataset["eval"]
        text_column = "sentence"
    else:
        print("Loading datasets from HuggingFace...")
        dataset = load_huggingface_dataset(args.dataset_name)
        if dataset is None:
            sys.exit("Failed to load dataset")

        training_dataset = dataset[args.dataset_split_train]
        eval_dataset = dataset[args.dataset_split_eval]

        # Determine text column name
        if "normalized_text" in training_dataset.column_names:
            text_column = "normalized_text"
        elif "sentence" in training_dataset.column_names:
            text_column = "sentence"
        elif "text" in training_dataset.column_names:
            text_column = "text"
        else:
            sys.exit(
                "Dataset must contain 'normalized_text', 'sentence', or 'text' column"
            )

    print(f"Training examples: {len(training_dataset)}")
    print(f"Evaluation examples: {len(eval_dataset)}")

    # Filter out problematic examples (too short audio or too long text)
    print("Filtering problematic audio/text pairs...")

    def is_valid_example(example):
        """Check if audio is long enough and text is not too long"""
        # Get audio array
        if "audio" in example:
            audio_data = example["audio"]
            if isinstance(audio_data, dict) and "array" in audio_data:
                audio_array = audio_data["array"]
            else:
                return True  # Can't check, assume valid
        else:
            return True

        text = example.get(text_column, "")

        # Audio must be at least 0.5 seconds (8000 samples at 16kHz)
        # and text must not be too long relative to audio
        audio_length = len(audio_array)
        text_length = len(text)

        # Minimum audio length: 0.5 seconds
        if audio_length < 8000:
            return False

        # Max text length: roughly 1 char per 500 samples (very conservative)
        # For 1 second audio (16000 samples), allow ~32 chars
        max_text_length = audio_length // 500
        if text_length > max_text_length:
            return False

        return True

    original_train_size = len(training_dataset)
    original_eval_size = len(eval_dataset)

    training_dataset = training_dataset.filter(is_valid_example)
    eval_dataset = eval_dataset.filter(is_valid_example)

    filtered_train = original_train_size - len(training_dataset)
    filtered_eval = original_eval_size - len(eval_dataset)

    if filtered_train > 0:
        print(
            f"Filtered {filtered_train} training examples ({filtered_train/original_train_size*100:.1f}%)"
        )
    if filtered_eval > 0:
        print(
            f"Filtered {filtered_eval} evaluation examples ({filtered_eval/original_eval_size*100:.1f}%)"
        )

    print(f"Final - Training examples: {len(training_dataset)}")
    print(f"Final - Evaluation examples: {len(eval_dataset)}")

    print("Creating vocabulary (vocab.json)")
    create_vocab_dict(
        references=training_dataset[text_column],
        word_delimiter=args.word_delimiter_token,
        vocab_fname="tmp_vocab.json",
    )

    # Get pretrained model
    pretrained_model = get_model_name(
        args.pretrained_model, language_family=args.lang_family
    )

    # Initialize trainer
    ft_trainer = Wav2VecFineTuner(
        vocab_json_file="tmp_vocab.json",
        word_delimiter_token=args.word_delimiter_token,
        pretrained_model=pretrained_model,
        output_model_name=args.output_model,
        no_cuda=args.no_cuda,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        mask_time_prob=args.mask_time_prob,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        keep_lm=args.keep_lm,
    )

    # Prepare datasets
    print("Preprocessing training dataset...")
    training_dataset = training_dataset.map(
        ft_trainer.prepare_dataset,
        remove_columns=training_dataset.column_names,
    )

    print("Preprocessing evaluation dataset...")
    eval_dataset = eval_dataset.map(
        ft_trainer.prepare_dataset,
        remove_columns=eval_dataset.column_names,
    )

    # Start training
    print("Starting training...")
    ft_trainer.train_model(training_set=training_dataset, eval_set=eval_dataset)

    # Cleanup
    if os.path.exists("tmp_vocab.json"):
        os.remove("tmp_vocab.json")
