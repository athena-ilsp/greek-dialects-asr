"""
Fine-tune a wav2vec model on pomak
"""
import argparse
import itertools
from pathlib import Path

from text_normalizer import normalize_txt

parser = argparse.ArgumentParser("Script to fine-tune a wav2vec model")

parser.add_argument(
    "--corpus_path",
    type=str,
    help="All the txt reference files of the corpus",
    default="/data/scratch/filotis/studio/",
)
args = parser.parse_args()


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


references = collect_references_from_path(reference_path=args.corpus_path)

alphabet_characters = list(references)
labels = set(list(itertools.chain(*alphabet_characters)))
dictionary = {c: i for i, c in enumerate(labels)}
