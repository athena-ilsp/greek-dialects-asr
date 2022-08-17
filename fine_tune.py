"""
Fine-tune a wav2vec model on pomak
"""
import argparse
import itertools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import librosa
import numpy as np
import pandas as pd
import torch
from jiwer import cer, wer
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from datasets import load_dataset
from text_normalizer import normalize_txt


def create_dataset_csv(
    corpus_path, dataset_name, sampling_rate=16000, load_speech_array=False,
):
    """Create a csv containing the normalized reference and the speech arrays.
    @corpus_path: the path containing wav/mp3 files and their reference txt files
    @sampling_rate: the audio sampling rate (16000 by default)
    @dataset_name: the output csv dataset name"""
    audio_paths = Path(corpus_path).rglob("*.[wm][ap][v3]")  # wav or mp3

    normalized_ref = []
    paths = []
    speech_arrays = []
    for audio_fname in audio_paths:
        reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
        # proceed only if there's a reference file as well
        if os.path.isfile(reference_fname):
            normalized_ref.append(normalize_txt(reference_fname))
            paths.append(audio_fname)
            if load_speech_array:
                speech_array, _ = librosa.load(audio_fname, sr=sampling_rate)
            else:
                # we will load it later, when reading the dataset
                speech_array = []
            speech_arrays.append(speech_array)
    dataset = pd.DataFrame(
        {"sentence": normalized_ref, "path": paths, "array": speech_arrays,}
    )
    dataset.to_csv(dataset_name)


class Wav2VecFineTuner:
    """class with helper scripts to allow fine-tuning of a wav2vec model"""

    def __init__(
        self,
        vocab_json_file,
        word_delimiter_token,
        pretrained_model,
        output_model_name,
        no_cuda,
    ):
        tokenizer = Wav2Vec2CTCTokenizer(
            vocab_json_file,
            unk_token="[UNK]",
            pad_token="[PAD]",
            word_delimiter_token=word_delimiter_token,
            # padding=True,  # ADDED
        )

        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,  # False to remove
            return_attention_mask=True,
            # padding=True,  # added
        )

        self.processor = Wav2Vec2Processor(
            feature_extractor=feature_extractor, tokenizer=tokenizer
        )
        self.processor.save_pretrained(os.path.basename(output_model_name))

        # might need to adapt hyperparams
        self.model = Wav2Vec2ForCTC.from_pretrained(
            pretrained_model,
            attention_dropout=0.1,
            hidden_dropout=0.1,
            feat_proj_dropout=0.0,
            mask_time_prob=0.05,
            layerdrop=0.1,
            ctc_loss_reduction="mean",
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        # the vocabulary size will probably have a different size than the original model,
        # we need to set it here
        self.model.vocab_size = len(self.processor.tokenizer)
        self.model.freeze_feature_encoder()
        self.model.gradient_checkpointing_enable()

        # set training params
        self.training_args = TrainingArguments(
            output_dir=args.output_model,
            group_by_length=False,  # True,
            per_device_train_batch_size=16,  # 4?
            gradient_accumulation_steps=2,
            evaluation_strategy="steps",
            num_train_epochs=30,
            fp16=not no_cuda,  # can only use with CUDA
            save_steps=100,
            eval_steps=100,
            logging_steps=10,
            learning_rate=3e-4,
            warmup_steps=500,
            save_total_limit=2,
            no_cuda=no_cuda,  # added
        )

    def prepare_dataset(self, batch, word_delimiter_token, sampling_rate=16000):
        """prepares the input values and labels for training"""

        if word_delimiter_token != " ":
            # further pre-process the reference to replace space with the correct word delimiter
            batch["sentence"] = batch["sentence"].replace(" ", word_delimiter_token)

        # At first I loaded the wav file in a numpy array in the dataset.
        # However, we still need to load it because it's stored as a string in the csv file
        # batch['array'] = np.frombuffer(f"{batch['array']}".encode(), dtype=np.float16)
        # So the alternative is to load the file here.
        batch["array"], _ = librosa.load(batch["path"], sr=sampling_rate)

        batch["input_values"] = self.processor(
            batch["array"], sampling_rate=sampling_rate
        ).input_values[0]

        with self.processor.as_target_processor():
            batch["labels"] = self.processor(batch["sentence"]).input_ids
        return batch

    def compute_metrics(self, pred):
        """compute WER"""
        pred_logits = pred.predictions
        pred_ids = np.argmax(pred_logits, axis=-1)

        pred.label_ids[pred.label_ids == -100] = self.processor.tokenizer.pad_token_id

        pred_str = self.processor.batch_decode(pred_ids)
        # we do not want to group tokens when computing the metrics
        label_str = self.processor.batch_decode(pred.label_ids, group_tokens=False)

        wer_result = wer(truth=label_str, hypothesis=pred_str)
        cer_result = cer(truth=label_str, hypothesis=pred_str)
        return {"wer": wer_result, "cer": cer_result}

    def train_model(self, training_set, test_set):
        """start model training/fine-tuning"""
        trainer = Trainer(
            model=self.model,
            data_collator=DataCollatorCTCWithPadding(
                processor=self.processor, padding=True
            ),
            args=self.training_args,
            compute_metrics=self.compute_metrics,
            train_dataset=training_set,
            eval_dataset=test_set,
            tokenizer=self.processor.feature_extractor,
        )
        trainer.train()


def parse_arguments():
    """helper script to parse command line arguments"""
    parser = argparse.ArgumentParser("Script to fine-tune a wav2vec model")

    parser.add_argument(
        "--corpus-dir",
        type=str,
        help="A path to the corpus containing the audio files (*.wav) and the respective \
            reference files (*.txt)",
        default="/data/scratch/filotis/studio/",
    )
    parser.add_argument(
        "--pretrained-model",
        # default="facebook/wav2vec2-large-xlsr-53",
        default="classla/wav2vec2-large-slavic-parlaspeech-hr",
        help="The model that will be fine-tuned",
    )
    parser.add_argument(
        "--output-model",
        default="./wav2vec2-large-xlsr-pomak-demo",
        help="The name of the resulting fine-tuned model",
    )
    parser.add_argument(
        "--vocab-json-file",
        default="vocab.json",
        help="The name of the vocabulary output file.",
    )
    parser.add_argument(
        "--word-delimiter-token",
        default=" ",
        help="The token separating words. You might want to use a pipe instead of\
            a space to make it more visible",
    )
    parser.add_argument(
        "--create-dataset",
        default=False,
        action="store_true",
        help="Whether to create the csv dataset based on a corpus path",
    )
    parser.add_argument(
        "--dataset-name",
        default="studio_pomak_recordings.csv",
        help="The csv name of the local dataset",
    )
    parser.add_argument(
        "--cuda", help="Whether to use the GPU", default=False, action="store_true",
    )

    return parser.parse_args()


def create_vocab_dict(references, word_delimiter, vocab_fname):
    """prepares the vocab.json file and the labels based on the reference files"""

    alphabet_characters = list(references)
    # ignore the blank space/word delimiter for now, we'll add it at the very end
    sorted_labels = [
        x
        for x in sorted(set(list(itertools.chain(*alphabet_characters))))
        if x not in [" ", word_delimiter]
    ]
    vocab_dict = {c: i for i, c in enumerate(sorted_labels)}
    # add UNK(ownn) and PAD(ding) characters
    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)
    # add the word delimiter at the end
    vocab_dict[word_delimiter] = len(vocab_dict)
    # save dict to file
    with open(vocab_fname, "w", encoding="utf-8") as vocab_file:
        json.dump(vocab_dict, vocab_file)


@dataclass
class DataCollatorCTCWithPadding:
    """
    Data collator that will dynamically pad the inputs received.
    Args:
        processor (:class:`~transformers.Wav2Vec2Processor`)
            The processor used for proccessing the data.
        padding (:obj:`bool`, :obj:`str` or :
            class:`~transformers.tokenization_utils_base.PaddingStrategy`, `optional`,
        defaults to :obj:`True`):
            Select a strategy to pad the returned sequences (according to the model's padding
            side and padding index)
            among:
            * :obj:`True` or :obj:`'longest'`: Pad to the longest sequence in the batch
                    (or no padding if only a single
              sequence if provided).
            * :obj:`'max_length'`: Pad to a maximum length specified with the argument
                    :obj:`max_length` or to the maximum acceptable input length for the
                    model if that argument is not provided.
            * :obj:`False` or :obj:`'do_not_pad'` (default): No padding (i.e., can output
                a batch with sequences of different lengths).
        max_length (:obj:`int`, `optional`):
            Maximum length of the ``input_values`` of the returned list and
            optionally padding length (see above).
        max_length_labels (:obj:`int`, `optional`):
            Maximum length of the ``labels`` returned list and
            optionally padding length (see above).
        pad_to_multiple_of (:obj:`int`, `optional`):
            If set will pad the sequence to a multiple of the provided value.
            This is especially useful to enable the use of Tensor Cores on NVIDIA
            hardware with compute capability >= 7.5 (Volta).
    """

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    max_length_labels: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    pad_to_multiple_of_labels: Optional[int] = None

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lenghts and need
        # different padding methods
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
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(
                label_features,
                padding=self.padding,
                max_length=self.max_length_labels,
                pad_to_multiple_of=self.pad_to_multiple_of_labels,
                return_tensors="pt",
            )

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels
        return batch


if __name__ == "__main__":
    args = parse_arguments()

    if args.create_dataset:
        if not args.corpus_dir:
            sys.exit(
                "In order to create a csv dataset you need to provide a \
                --corpus-dir with reference (.txt) and audio (.wav) files"
            )
        # create a csv file with the normalized reference sentence(s) and the wav file path
        create_dataset_csv(corpus_path=args.corpus_dir, dataset_name=args.dataset_name)

    training_dataset = load_dataset("csv", data_files=args.dataset_name, split="train")
    test_dataset = training_dataset  # or load test split if available

    # create the vocab.json file
    create_vocab_dict(
        references=training_dataset["sentence"],
        word_delimiter=args.word_delimiter_token,
        vocab_fname=args.vocab_json_file,
    )

    ft_trainer = Wav2VecFineTuner(
        vocab_json_file=args.vocab_json_file,
        word_delimiter_token=args.word_delimiter_token,
        pretrained_model=args.pretrained_model,
        output_model_name=args.output_model,
        no_cuda=not args.cuda,
    )

    training_dataset = training_dataset.map(
        lambda x: ft_trainer.prepare_dataset(x, args.word_delimiter_token), num_proc=4
    )
    test_dataset = test_dataset.map(
        lambda x: ft_trainer.prepare_dataset(x, args.word_delimiter_token), num_proc=4
    )

    ft_trainer.train_model(training_set=training_dataset, test_set=test_dataset)
