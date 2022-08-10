"""
Fine-tune a wav2vec model on pomak
"""
import argparse
import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import librosa
import numpy as np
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

from text_normalizer import normalize_txt


class PomakDataset(torch.utils.data.Dataset):
    """Pomak Dataset"""

    def __init__(self, path, sentence, array):
        self.path = path
        self.sentence = sentence
        self.array = array
        self.input_values = {}
        self.labels = {}

    def __getitem__(self, key):
        """overwrites __getitem__ to return value of each key"""
        if key == "path":
            return self.path
        if key == "sentence":
            return self.sentence
        if key == "array":
            return self.array
        if key == "input_values":
            return self.input_values
        if key == "labels":
            return self.labels
        return None

    def __setitem__(self, item, value):
        if item == "input_values":
            self.input_values = value
        elif item == "labels":
            self.labels = value

    def __len__(self):
        return len(self.sentence)

    def __maxlen__(self):
        longer_sentence = max(
            self.input_values, key=lambda k: len(self.input_values[k])
        )
        return len(self.input_values[longer_sentence])

    def __maxlenlabels__(self):
        return max([len(x) for x in self.labels])


class Wav2VecFineTuner:
    """class with helper scripts to allow fine-tuning of a wav2vec model"""

    def __init__(
        self, vocab_json_file, word_delimiter_token, pretrained_model, output_model_name
    ):
        tokenizer = Wav2Vec2CTCTokenizer(
            vocab_json_file,
            unk_token="[UNK]",
            pad_token="[PAD]",
            word_delimiter_token=word_delimiter_token,
            padding=True,  # ADDED
        )

        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
            padding=True,  # added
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
            vocab_size=len(self.processor.tokenizer),
        )
        self.model.freeze_feature_encoder()
        self.model.gradient_checkpointing_enable()

        # set training params
        self.training_args = TrainingArguments(
            output_dir=args.output_model,
            group_by_length=True,
            per_device_train_batch_size=1,  # 16,
            gradient_accumulation_steps=2,
            evaluation_strategy="steps",
            num_train_epochs=30,
            fp16=True,
            save_steps=100,
            eval_steps=100,
            logging_steps=10,
            learning_rate=3e-4,
            warmup_steps=500,
            save_total_limit=2,
        )

    def prepare_dataset(self, audio_path, sampling_rate=16000):
        """load the input (wav and reference) files in the expected dataset format"""
        audio_paths = Path(audio_path).rglob("*.[wm][ap][v3]")  # wav or mp3

        references = []
        paths = []
        speech_arrays = []
        # audio_info = []
        for audio_fname in audio_paths:
            reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
            # proceed only if there's a reference file as well
            if os.path.isfile(reference_fname):
                references.append(normalize_txt(reference_fname))
                paths.append(audio_fname)
                speech_array, _ = librosa.load(audio_fname, sr=sampling_rate)
                speech_arrays.append(speech_array)
        batch = PomakDataset(
            path=paths, sentence=references, array=np.array(speech_arrays)
        )
        for idx, s_array in enumerate(batch["array"]):
            batch["input_values"][idx] = self.processor(
                s_array, sampling_rate=sampling_rate
            ).input_values[0]
        # FIXME: add padding to allow batches
        # batch["input_values"] = self.processor(
        #    batch["array"], sampling_rate=sampling_rate
        # ).input_values[0]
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
        print(training_set.__maxlen__(), training_set.__maxlenlabels__())
        print("----")
        trainer = Trainer(
            model=self.model,
            data_collator=DataCollatorCTCWithPadding(
                processor=self.processor,
                padding=True,
                max_length=max(
                    [training_set.__maxlen__(), test_set.__maxlen__()]
                ),  # ADDED
                max_length_labels=max(
                    [training_set.__maxlenlabels__(), test_set.__maxlenlabels__()]
                ),  # added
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
        "--corpus_dir",
        type=str,
        help="A path to the corpus containing the audio files (*.wav) and the respective \
            reference files (*.txt)",
        default="/data/scratch/filotis/studio/",
    )
    parser.add_argument(
        "--pretrained_model",
        default="facebook/wav2vec2-large-xlsr-53",
        help="The model that will be fine-tuned",
    )
    parser.add_argument(
        "--output_model",
        default="./wav2vec2-large-xlsr-pomak-demo",
        help="The name of the resulting fine-tuned model",
    )
    parser.add_argument(
        "--vocab_json_file",
        default="vocab.json",
        help="The name of the vocabulary output file.",
    )
    parser.add_argument(
        "--word_delimiter_token",
        default=" ",
        help="The token separating words. You might want to use a pipe instead of a space to make it more visible",
    )

    return parser.parse_args()


def collect_references_from_path(reference_path):
    """
    Helper function that loops through a directory and looks for
    reference txt files. It returns a list of all normalized text
    @txt_path: path to reference files
    """
    ref_list = []
    reference_files = Path(reference_path).rglob("*.txt")
    for ref in reference_files:
        ref_list.append(normalize_txt(txt_path=ref))
    return ref_list


def create_vocab_dict(reference_path, word_delimiter, vocab_fname):
    """prepares the vocab.json file and the labels based on the reference files"""
    references = collect_references_from_path(reference_path=reference_path)

    alphabet_characters = list(references)
    sorted_labels = sorted(set(list(itertools.chain(*alphabet_characters))))
    vocab_dict = {c: i for i, c in enumerate(sorted_labels)}
    # (optionally) make it clear that the space is a separate token, by adding a different char
    if word_delimiter != " ":
        vocab_dict[word_delimiter] = vocab_dict[" "]
        del vocab_dict[" "]
    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)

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
    # prepare vocab.json file
    create_vocab_dict(
        reference_path=args.corpus_dir,
        word_delimiter=args.word_delimiter_token,
        vocab_fname=args.vocab_json_file,
    )

    ft_trainer = Wav2VecFineTuner(
        vocab_json_file=args.vocab_json_file,
        word_delimiter_token=args.word_delimiter_token,
        pretrained_model=args.pretrained_model,
        output_model_name=args.output_model,
    )
    training_dataset = ft_trainer.prepare_dataset(audio_path=args.corpus_dir)
    test_dataset = training_dataset

    ft_trainer.train_model(training_set=training_dataset, test_set=test_dataset)
