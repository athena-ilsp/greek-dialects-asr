#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calculate tokens and utterances statistics from HuggingFace datasets.
Analyzes the 'normalized_text' column.
"""

import argparse
import json
from typing import Dict

import pandas as pd
from datasets import load_dataset


def count_tokens(text: str) -> int:
    """Count tokens (whitespace-separated words) in text."""
    if not text or pd.isna(text):
        return 0
    return len(text.split())


def calculate_stats(dataset, text_column: str = "normalized_text") -> Dict:
    """Calculate comprehensive statistics for the dataset."""

    # Extract all texts
    texts = [item[text_column] for item in dataset if text_column in item]

    # Calculate token counts for each utterance
    token_counts = [count_tokens(text) for text in texts]

    # Calculate statistics
    stats = {
        "total_utterances": len(texts),
        "total_tokens": sum(token_counts),
        "mean_tokens_per_utterance": (
            sum(token_counts) / len(token_counts) if token_counts else 0
        ),
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "median_tokens": (
            sorted(token_counts)[len(token_counts) // 2] if token_counts else 0
        ),
        "empty_utterances": sum(1 for count in token_counts if count == 0),
        "token_distribution": {
            "1-5_tokens": sum(1 for c in token_counts if 1 <= c <= 5),
            "6-10_tokens": sum(1 for c in token_counts if 6 <= c <= 10),
            "11-20_tokens": sum(1 for c in token_counts if 11 <= c <= 20),
            "21-50_tokens": sum(1 for c in token_counts if 21 <= c <= 50),
            "50+_tokens": sum(1 for c in token_counts if c > 50),
        },
    }

    return stats


def format_stats_table(all_stats: Dict[str, Dict], group_by_split: bool = False) -> str:
    """Format statistics as a readable table."""
    lines = []
    lines.append("\n" + "=" * 110)
    lines.append("DATASET STATISTICS SUMMARY")
    lines.append("=" * 110)

    if group_by_split:
        # Group by split first, then dataset
        splits = set()
        datasets = set()
        for key in all_stats.keys():
            if "::" in key:
                dataset, split = key.split("::")
                splits.add(split)
                datasets.add(dataset)

        # Per-split breakdown
        for split in sorted(splits):
            lines.append(f"\n{'='*110}")
            lines.append(f"SPLIT: {split.upper()}")
            lines.append(f"{'='*110}")
            lines.append(
                f"\n{'Dataset':<40} {'Utterances':>12} {'Total Tokens':>15} {'Avg Tokens':>12} {'Min':>6} {'Max':>6}"
            )
            lines.append("-" * 110)

            split_stats = {
                k: v for k, v in all_stats.items() if k.endswith(f"::{split}")
            }
            split_total_utt = 0
            split_total_tok = 0

            for dataset_key, stats in sorted(split_stats.items()):
                dataset_name = dataset_key.split("::")[0]
                short_name = dataset_name.replace("ilsp/", "").replace(
                    "-speech-corpus", ""
                )
                lines.append(
                    f"{short_name:<40} "
                    f"{stats['total_utterances']:>12,} "
                    f"{stats['total_tokens']:>15,} "
                    f"{stats['mean_tokens_per_utterance']:>12.2f} "
                    f"{stats['min_tokens']:>6} "
                    f"{stats['max_tokens']:>6}"
                )
                split_total_utt += stats["total_utterances"]
                split_total_tok += stats["total_tokens"]

            # Split subtotal
            lines.append("-" * 110)
            avg_tokens = split_total_tok / split_total_utt if split_total_utt > 0 else 0
            lines.append(
                f"{'SUBTOTAL (' + split + ')':<40} "
                f"{split_total_utt:>12,} "
                f"{split_total_tok:>15,} "
                f"{avg_tokens:>12.2f} "
                f"{'-':>6} "
                f"{'-':>6}"
            )

        # Per-dataset totals (across all splits)
        lines.append("\n" + "=" * 110)
        lines.append("TOTAL PER DATASET (ALL SPLITS COMBINED)")
        lines.append("=" * 110)
        lines.append(
            f"\n{'Dataset':<40} {'Utterances':>12} {'Total Tokens':>15} {'Avg Tokens':>12} {'Splits':>8}"
        )
        lines.append("-" * 110)

        dataset_totals = {}
        for dataset in sorted(datasets):
            dataset_utt = 0
            dataset_tok = 0
            dataset_splits = []

            for key, stats in all_stats.items():
                if key.startswith(dataset + "::"):
                    dataset_utt += stats["total_utterances"]
                    dataset_tok += stats["total_tokens"]
                    dataset_splits.append(key.split("::")[1])

            short_name = dataset.replace("ilsp/", "").replace("-speech-corpus", "")
            avg_tokens = dataset_tok / dataset_utt if dataset_utt > 0 else 0
            splits_str = "+".join(sorted(dataset_splits))

            lines.append(
                f"{short_name:<40} "
                f"{dataset_utt:>12,} "
                f"{dataset_tok:>15,} "
                f"{avg_tokens:>12.2f} "
                f"{splits_str:>8}"
            )

            dataset_totals[dataset] = {
                "utterances": dataset_utt,
                "tokens": dataset_tok,
                "avg": avg_tokens,
            }

        # Grand total
        lines.append("\n" + "=" * 110)
        lines.append("GRAND TOTAL (ALL DATASETS, ALL SPLITS)")
        lines.append("=" * 110)
    else:
        # Create header
        lines.append(
            f"\n{'Dataset':<40} {'Utterances':>12} {'Total Tokens':>15} {'Avg Tokens':>12} {'Min':>6} {'Max':>6}"
        )
        lines.append("-" * 110)

        # Add rows
        for dataset_key, stats in sorted(all_stats.items()):
            if "::" in dataset_key:
                dataset_name, split = dataset_key.split("::")
                short_name = f"{dataset_name.replace('ilsp/', '').replace('-speech-corpus', '')} [{split}]"
            else:
                short_name = dataset_key.replace("ilsp/", "").replace(
                    "-speech-corpus", ""
                )

            lines.append(
                f"{short_name:<40} "
                f"{stats['total_utterances']:>12,} "
                f"{stats['total_tokens']:>15,} "
                f"{stats['mean_tokens_per_utterance']:>12.2f} "
                f"{stats['min_tokens']:>6} "
                f"{stats['max_tokens']:>6}"
            )

    # Add grand totals
    lines.append("-" * 110)
    total_utterances = sum(s["total_utterances"] for s in all_stats.values())
    total_tokens = sum(s["total_tokens"] for s in all_stats.values())
    avg_tokens = total_tokens / total_utterances if total_utterances > 0 else 0

    lines.append(
        f"{'TOTAL':<40} "
        f"{total_utterances:>12,} "
        f"{total_tokens:>15,} "
        f"{avg_tokens:>12.2f} "
        f"{'-':>6} "
        f"{'-':>6}"
    )
    lines.append("=" * 110)

    return "\n".join(lines)


def format_detailed_stats(dataset_name: str, stats: Dict) -> str:
    """Format detailed statistics for a single dataset."""
    short_name = dataset_name.replace("ilsp/", "").replace("-speech-corpus", "")
    lines = []
    lines.append(f"\n{'='*80}")
    lines.append(f"DETAILED STATISTICS: {short_name}")
    lines.append(f"{'='*80}")
    lines.append(f"Total Utterances:        {stats['total_utterances']:>10,}")
    lines.append(f"Total Tokens:            {stats['total_tokens']:>10,}")
    lines.append(
        f"Mean Tokens/Utterance:   {stats['mean_tokens_per_utterance']:>10.2f}"
    )
    lines.append(f"Median Tokens:           {stats['median_tokens']:>10}")
    lines.append(f"Min Tokens:              {stats['min_tokens']:>10}")
    lines.append(f"Max Tokens:              {stats['max_tokens']:>10}")
    lines.append(f"Empty Utterances:        {stats['empty_utterances']:>10}")

    lines.append(f"\nToken Distribution:")
    lines.append(
        f"  1-5 tokens:            {stats['token_distribution']['1-5_tokens']:>10,} "
        f"({stats['token_distribution']['1-5_tokens']/stats['total_utterances']*100:>5.1f}%)"
    )
    lines.append(
        f"  6-10 tokens:           {stats['token_distribution']['6-10_tokens']:>10,} "
        f"({stats['token_distribution']['6-10_tokens']/stats['total_utterances']*100:>5.1f}%)"
    )
    lines.append(
        f"  11-20 tokens:          {stats['token_distribution']['11-20_tokens']:>10,} "
        f"({stats['token_distribution']['11-20_tokens']/stats['total_utterances']*100:>5.1f}%)"
    )
    lines.append(
        f"  21-50 tokens:          {stats['token_distribution']['21-50_tokens']:>10,} "
        f"({stats['token_distribution']['21-50_tokens']/stats['total_utterances']*100:>5.1f}%)"
    )
    lines.append(
        f"  50+ tokens:            {stats['token_distribution']['50+_tokens']:>10,} "
        f"({stats['token_distribution']['50+_tokens']/stats['total_utterances']*100:>5.1f}%)"
    )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate token and utterance statistics from HuggingFace datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "ilsp/aperathiot-speech-corpus",
            "ilsp/lesbian-speech-corpus",
            "ilsp/cretan-extended-speech-corpus",
            "ilsp/cappadocian-speech-corpus",
        ],
        help="List of dataset names to analyze",
    )
    parser.add_argument(
        "--split",
        default="all",
        help="Dataset split to analyze (default: test). Use 'all' to process all available splits.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Specific splits to analyze (e.g., train test validation). Overrides --split if provided.",
    )
    parser.add_argument(
        "--text-column",
        default="normalized_text",
        help="Column name containing text (default: normalized_text)",
    )
    parser.add_argument(
        "--output",
        default="dataset_statistics.json",
        help="Output JSON file for statistics (default: dataset_statistics.json)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print detailed statistics for each dataset",
    )

    args = parser.parse_args()

    all_stats = {}

    # Determine which splits to process
    if args.splits:
        splits_to_process = args.splits
    elif args.split.lower() == "all":
        splits_to_process = ["train", "test", "validation"]
    else:
        splits_to_process = [args.split]

    process_multiple_splits = len(splits_to_process) > 1

    print(f"\nAnalyzing {len(args.datasets)} datasets...")
    print(f"Splits: {', '.join(splits_to_process)}")
    print(f"Text column: {args.text_column}")
    print("-" * 80)

    for dataset_name in args.datasets:
        for split in splits_to_process:
            dataset_key = (
                f"{dataset_name}::{split}" if process_multiple_splits else dataset_name
            )
            print(f"\nLoading {dataset_name} [{split}]...", end=" ", flush=True)

            try:
                dataset = load_dataset(dataset_name, split=split)
                print(f"✓ ({len(dataset)} samples)")

                # Calculate statistics
                stats = calculate_stats(dataset, args.text_column)
                all_stats[dataset_key] = stats

                # Print detailed stats if requested
                if args.detailed:
                    display_name = (
                        f"{dataset_name} [{split}]"
                        if process_multiple_splits
                        else dataset_name
                    )
                    print(format_detailed_stats(display_name, stats))

            except Exception as e:
                print(f"✗ Error: {e}")
                continue

    # Print summary table
    print(format_stats_table(all_stats, group_by_split=process_multiple_splits))

    # Save to JSON
    print(f"\nSaving statistics to {args.output}...")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print("✓ Done!")


if __name__ == "__main__":
    main()
