"""Helper script to create a dataset with a pre-processed reference text and the wav file path"""
import argparse
import os
from pathlib import Path

import librosa
import pandas as pd

from text_normalizer import normalize_txt


def create_dataset_csv(
    corpus_path,
    dataset_name,
    duration_threshold,
    split_training_fraction,
    seed,
    preprocess,
    do_lowercase,
    encoding,
    lang_code,
):
    """Create a csv containing the normalized reference and the speech arrays.
    @corpus_path: the path containing wav/mp3 files and their reference txt files
    @dataset_name: the output csv dataset name"""
    audio_paths = Path(corpus_path).rglob("*.[wm][ap][v3]")  # wav or mp3
    normalized_ref = []
    paths = []
    for audio_fname in audio_paths:
        if duration_threshold:
            duration = librosa.get_duration(filename=audio_fname)
            if duration > duration_threshold:
                # skipping audio file because it's too long
                print("Skipping:", audio_fname, f"({duration}s)")
                continue
        reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
        # proceed only if there's a reference file as well
        if os.path.isfile(reference_fname):
            if not preprocess:
                # in some cases, the transcription is already pre-processed; just load it as is.
                with open(reference_fname, "r", encoding=encoding) as file:
                    normalized_text = file.read().replace("\n", " ")
            else:
                normalized_text = normalize_txt(
                    txt_path=reference_fname,
                    do_lowercase=do_lowercase,
                    encoding=encoding,
                    lang_code=lang_code,
                )

            if normalized_text:
                # make sure that the normalized text contains words
                normalized_ref.append(normalized_text)
                paths.append(audio_fname)
    dataset = pd.DataFrame({"path": paths, "sentence": normalized_ref})
    # write to csv without an index column

    if split_training_fraction < 1.0:
        training_set = dataset.sample(frac=split_training_fraction, random_state=seed)
        # Creating dataframe with rest of the values
        test_set = dataset.drop(training_set.index)

        training_set.to_csv(f"training_{dataset_name}", index=False)
        test_set.to_csv(f"test_{dataset_name}", index=False)
    else:  # no splitting into training/test
        dataset.to_csv(dataset_name, index=False)


def parse_arguments():
    """helper script to parse command line arguments"""
    parser = argparse.ArgumentParser(
        "Script to create a dataset in a csv format in order to \
        use it with the dataloader when fine-tuning a model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--corpus-dir",
        type=str,
        help="A path to the corpus containing the audio files (*.wav) and the respective \
            reference files (*.txt). E.g., /data/scratch/filotis/studio/ on asimov",
        required=True,
    )
    parser.add_argument(
        "--dataset-name",
        help="The csv name of the output dataset. If used together with --split-training-fraction, \
            the prefix 'test' and 'training' will be added to the name.",
        required=True,
    )
    parser.add_argument(
        "--cutoff-duration",
        type=float,
        help="Only include audio segments that have a total duration less \
            than the threshold (in seconds).",
    )
    parser.add_argument(
        "--split-training-fraction",
        default=1.0,
        type=float,
        help="To split the dataset into training and test datasets, choose a fraction for the \
            training set split. If you don't want to split the dataset at all, leave the \
                default '1.0' for the training fraction.",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="This is used for reproducability together with the training \
            fraction when splitting into training and test sets",
    )
    parser.add_argument(
        "--encoding",
        help="Text file encoding. Use utf-8-sig for pomak, or utf-8 for other languages",
        default="utf-8-sig",
    )
    parser.add_argument(
        "--lang-code",
        help="Language code; it is mainly needed for number/date conversion.",
        default="pk",
    )
    parser.add_argument(
        "--no-preprocessing",
        dest="preprocess",
        action="store_false",
        default=True,
        help="Use this flag if the transcript is already preprocessed. The destination value is "
        "'preprocess' which, by default, is set to True.",
    )
    parser.add_argument(
        "--no-lowercasing",
        dest="lowercase",
        action="store_false",
        default=True,
        help="Use this flag to disable text lowercasing when pre-processing. The destination value "
        "is 'lowercase' which, by default, is set to True.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # create a csv file with the normalized reference sentence(s) and the wav file path
    create_dataset_csv(
        corpus_path=args.corpus_dir,
        dataset_name=args.dataset_name,
        duration_threshold=args.cutoff_duration,
        split_training_fraction=args.split_training_fraction,
        seed=args.seed,
        preprocess=args.preprocess,
        do_lowercase=args.lowercase,
        encoding=args.encoding,
        lang_code=args.lang_code,
    )
