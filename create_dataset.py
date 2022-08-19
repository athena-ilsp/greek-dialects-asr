"""Helper script to create a dataset with a pre-processed reference text and the wav file path"""
import argparse
import os
from pathlib import Path

import pandas as pd

from text_normalizer import normalize_txt


def create_dataset_csv(corpus_path, dataset_name):
    """Create a csv containing the normalized reference and the speech arrays.
    @corpus_path: the path containing wav/mp3 files and their reference txt files
    @dataset_name: the output csv dataset name"""
    audio_paths = Path(corpus_path).rglob("*.[wm][ap][v3]")  # wav or mp3

    normalized_ref = []
    paths = []
    for audio_fname in audio_paths:
        reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
        # proceed only if there's a reference file as well
        if os.path.isfile(reference_fname):
            normalized_ref.append(normalize_txt(reference_fname))
            paths.append(audio_fname)
    dataset = pd.DataFrame({"sentence": normalized_ref, "path": paths})
    # write to csv without an index column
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
        default="pomak_dataset.csv",
        help="The csv name of the output dataset",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # create a csv file with the normalized reference sentence(s) and the wav file path
    create_dataset_csv(corpus_path=args.corpus_dir, dataset_name=args.dataset_name)
