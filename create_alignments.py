"""
Script to align wav and text files. The script is heavily based on
Moto Hira's tutorial:
https://pytorch.org/tutorials/intermediate/forced_alignment_with_torchaudio_tutorial.html

The process of alignment looks like the following:
1. Estimate the frame-wise label probability from audio waveform
2. Generate the trellis matrix which represents the probability of
   labels aligned at time step.
3. Find the most likely path from the trellis matrix.

In this example, we use torchaudio's Wav2Vec2 model for
acoustic feature extraction.
"""
import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from fine_tune import DEFAULT_MODEL_PER_LANG_FAMILY, get_model_name


def parse_arguments():
    """helper script to parse arguments"""
    parser = argparse.ArgumentParser(
        description="Align a reference file and a corresponding wav file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="A hugging face pre-trained model (local or remote). If you don't know which "
        "one to choose, look for the language family or a related language here: "
        "https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=downloads",
    )
    parser.add_argument(
        "--lang-family",
        type=str,
        help="In case you don't know which pre-trained model to use and you cannot look it up on "
        "huggingface, provide the language family and a relevant model will be selected for you."
        f"Currently supported options: {list(DEFAULT_MODEL_PER_LANG_FAMILY.keys())}",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        default=False,
        help="Use this flag to run on CPUs only, even if a GPU is available",
    )
    parser.add_argument(
        "--wav",
        type=str,
        help="the audio file that will be aligned",
    )
    parser.add_argument(
        "--ref",
        type=str,
        help="The *normalized* reference txt file with the transcription. "
        "If you need to normalize the files, refer to: "
        "python asr-text-preprocessing/asr_text_normalizer/normalizer.py -h",
    )
    parser.add_argument(
        "--audio-folder",
        type=str,
        help="Path to a folder containing multiple .wav files",
    )
    parser.add_argument(
        "--transcription-folder",
        type=str,
        help="Path to a folder containing the *normalized* reference .txt files of the "
        "audio files above. You can leave it empty if the .txt files are in the same "
        "folder as the audio files.",
    )
    parser.add_argument(
        "--word-delimiter-reference",
        default=" ",
        help="The word delimiter token of the reference text. Usually it's just a blank space.",
    )
    parser.add_argument(
        "--delimiter",
        default="\t",
        help="Output file delimiter (between onset, offset, and word)",
    )
    parser.add_argument(
        "--output-dir",
        default="alignment_files",
        help="The output dir containing all word segments",
    )
    parser.add_argument(
        "--show-plots-and-info",
        action="store_true",
        default=False,
        help="Use this flag to show all plots and alignment details",
    )
    parser.add_argument(
        "--save-word-segments",
        action="store_true",
        default=False,
        help="Use this flag to save all word segments into individual .wav files",
    )
    args, unknown = parser.parse_known_args()
    return args


def get_trellis(emission, tokens, blank_id=0):
    """Compares emission (prediction) to transcript tokens (ground truth)"""
    num_frame = emission.size(0)
    num_tokens = len(tokens)

    # Trellis has extra dimensions for both time axis and tokens.
    # The extra dim for tokens represents <SoS> (start-of-sentence)
    # The extra dim for time axis is for simplification of the code.
    trellis = torch.empty((num_frame + 1, num_tokens + 1))
    trellis[0, 0] = 0
    trellis[1:, 0] = torch.cumsum(emission[:, 0], 0)
    trellis[0, -num_tokens:] = -float("inf")
    trellis[-num_tokens:, 0] = float("inf")

    for t in range(num_frame):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            trellis[t, :-1] + emission[t, tokens],
        )
    return trellis


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


def backtrack(trellis, emission, tokens, blank_id=0):
    """Note: j and t are indices for trellis, which has extra dimensions
    for time and tokens at the beginning.
    When refering to time frame index `T` in trellis,
    the corresponding index in emission is `T-1`.
    Similarly, when refering to token index `J` in trellis,
    the corresponding index in transcript is `J-1`."""
    j = trellis.size(1) - 1
    t_start = torch.argmax(trellis[:, j]).item()

    path = []
    for t in range(t_start, 0, -1):
        # 1. Figure out if the current position was stay or change
        # Note (again):
        # `emission[J-1]` is the emission at time frame `J` of trellis dimension.
        # Score for token staying the same from time frame J-1 to T.
        stayed = trellis[t - 1, j] + emission[t - 1, blank_id]
        # Score for token changing from C-1 at T-1 to J at T.
        changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]

        # 2. Store the path with frame-wise probability.
        prob = emission[t - 1, tokens[j - 1] if changed > stayed else 0].exp().item()
        # Return token index and time index in non-trellis coordinate.
        path.append(Point(j - 1, t - 1, prob))

        # 3. Update the token
        if changed > stayed:
            j -= 1
            if j == 0:
                break
    else:
        raise ValueError("Failed to align")
    return path[::-1]


def plot_trellis_with_path(trellis, path):
    """To plot trellis with path, we take advantage of 'nan' value"""
    trellis_with_path = trellis.clone()
    for p in path:
        trellis_with_path[p.time_index, p.token_index] = float("nan")
    plt.imshow(trellis_with_path[1:, 1:].T, origin="lower")
    plt.title("The path found by backtracking")
    plt.show()


@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f"{self.label}\t({self.score:4.2f}): [{self.start:5d}, {self.end:5d})"

    @property
    def length(self):
        return self.end - self.start


def merge_repeats(path):
    i1, i2 = 0, 0
    segments = []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)
        segments.append(
            Segment(
                transcript[path[i1].token_index],
                path[i1].time_index,
                path[i2 - 1].time_index + 1,
                score,
            )
        )
        i1 = i2
    return segments


def plot_trellis_with_segments(trellis, segments, transcript, word_delimiter):
    """To plot trellis with path, we take advantage of 'nan' value"""
    trellis_with_path = trellis.clone()
    for i, seg in enumerate(segments):
        if seg.label != word_delimiter:
            trellis_with_path[seg.start + 1 : seg.end + 1, i + 1] = float("nan")

    fig, [ax1, ax2] = plt.subplots(2, 1, figsize=(16, 9.5))
    ax1.set_title("Path, label and probability for each label")
    ax1.imshow(trellis_with_path.T, origin="lower")
    ax1.set_xticks([])

    for i, seg in enumerate(segments):
        if seg.label != word_delimiter:
            ax1.annotate(seg.label, (seg.start + 0.7, i + 0.3), weight="bold")
            ax1.annotate(f"{seg.score:.2f}", (seg.start - 0.3, i + 4.3))

    ax2.set_title("Label probability with and without repetation")
    xs, hs, ws = [], [], []
    for seg in segments:
        if seg.label != word_delimiter:
            xs.append((seg.end + seg.start) / 2 + 0.4)
            hs.append(seg.score)
            ws.append(seg.end - seg.start)
            ax2.annotate(seg.label, (seg.start + 0.8, -0.07), weight="bold")
    ax2.bar(xs, hs, width=ws, color="gray", alpha=0.5, edgecolor="black")

    xs, hs = [], []
    for p in path:
        label = transcript[p.token_index]
        if label != word_delimiter:
            xs.append(p.time_index + 1)
            hs.append(p.score)

    ax2.bar(xs, hs, width=0.5, alpha=0.5)
    ax2.axhline(0, color="black")
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_ylim(-0.1, 1.1)
    plt.tight_layout()
    plt.show()


def merge_words(segments, word_delimiter):
    """merge the words"""
    words = []
    i1, i2 = 0, 0
    while i1 < len(segments):
        if i2 >= len(segments) or segments[i2].label == word_delimiter:
            if i1 != i2:
                segs = segments[i1:i2]
                word = "".join([seg.label for seg in segs])
                score = sum(seg.score * seg.length for seg in segs) / sum(
                    seg.length for seg in segs
                )
                words.append(
                    Segment(word, segments[i1].start, segments[i2 - 1].end, score)
                )
            i1 = i2 + 1
            i2 = i1
        else:
            i2 += 1
    return words


def get_emissions(processor, model, device, waveform):
    """Get the emissions. The expected audio file is a 16kHz mono wav.
    If you use a stereo channel, the expected input is waveform[0, :] instead of waveform[:]
    """
    with torch.inference_mode():
        inputs = processor(
            waveform[:],
            sampling_rate=16_000,
            return_tensors="pt",
            padding=True,
        ).to(device)

        logits = model(
            inputs.input_values,
            attention_mask=inputs.attention_mask
            if "attention_mask" in inputs
            else None,
        ).logits
        # The tutorial states that you should take the log softmax
        # (logits = torch.log_softmax(logits, dim=-1)) but this
        # produces erroneous results
    return logits[0].cpu().detach()


def plot_alignments(
    trellis, segments, word_segments, waveform, word_delimiter_token, sample_rate=16000
):
    trellis_with_path = trellis.clone()
    for i, seg in enumerate(segments):
        if seg.label != word_delimiter_token:
            trellis_with_path[seg.start + 1 : seg.end + 1, i + 1] = float("nan")

    fig, [ax1, ax2] = plt.subplots(2, 1, figsize=(16, 9.5))

    ax1.imshow(trellis_with_path[1:, 1:].T, origin="lower")
    ax1.set_xticks([])
    ax1.set_yticks([])

    for word in word_segments:
        ax1.axvline(word.start - 0.5)
        ax1.axvline(word.end - 0.5)

    for i, seg in enumerate(segments):
        if seg.label != word_delimiter_token:
            ax1.annotate(seg.label, (seg.start, i + 0.3))
            ax1.annotate(f"{seg.score:.2f}", (seg.start, i + 4), fontsize=8)

    # The original waveform
    ratio = waveform.size(0) / (trellis.size(0) - 1)
    ax2.plot(waveform)
    for word in word_segments:
        w_onset = ratio * word.start
        w_offset = ratio * word.end
        ax2.axvspan(w_onset, w_offset, alpha=0.1, color="red")
        ax2.annotate(f"{word.score:.2f}", (w_onset, 0.8))

    for seg in segments:
        if seg.label != word_delimiter_token:
            ax2.annotate(seg.label, (seg.start * ratio, 0.9))
    xticks = ax2.get_xticks()
    plt.xticks(xticks, xticks / sample_rate)
    ax2.set_xlabel("time [second]")
    ax2.set_yticks([])
    ax2.set_ylim(-1.0, 1.0)
    ax2.set_xlim(0, waveform.size(-1))
    plt.show()


def get_segment(word_segment, output_folder, save_segments, sample_rate=16000):
    """Save the aligned segment and return its onset, offset and label"""
    ratio = waveform.size(1) / (trellis.size(0) - 1)
    w_onset = int(ratio * word_segment.start)
    w_offset = int(ratio * word_segment.end)
    filename = os.path.join(output_folder, f"{i}_{word_segment.label}.wav")
    onset = round(w_onset / sample_rate, 3)
    offset = round(w_offset / sample_rate, 3)
    if save_segments:
        print(
            f"{word_segment.label} ({word_segment.score:.2f}): {onset} - {offset} sec"
        )
        segment = waveform[:, w_onset:w_offset]
        torchaudio.save(filename, segment, sample_rate)
    return (onset, offset, word_segment.label)


def file_to_string(filename, word_separator=" "):
    """Helper script to load a file into a string"""
    with open(filename, "r", encoding="utf-8") as f_in:
        # strip lines and ignore empty ones
        clean_lines = list(filter(None, (line.rstrip() for line in f_in)))
    return f"{word_separator}".join(clean_lines)


if __name__ == "__main__":
    args = parse_arguments()

    if not (
        (args.ref and args.wav)
        or (args.audio_folder and os.path.isdir(args.audio_folder))
    ):
        sys.exit(
            "Please provide either a .wav file (--wav) and its reference .txt file "
            " (--ref) or a folder (--audio-folder) containing multiple audio files, "
            "plus a --transcription-folder if the normalized transcription files are "
            "not in the same folder as the audio files."
        )

    device = torch.device(
        "cpu" if (args.no_cuda or not torch.cuda.is_available()) else "cuda"
    )

    # make sure that the output folder (where will we store the alignments) exists
    os.makedirs(args.output_dir, exist_ok=True)

    if args.audio_folder and not args.transcription_folder:
        print(
            "The transcription folder was not specified, will look for "
            f".txt files in the audio folder: {args.audio_folder}"
        )
        args.transcription_folder = args.audio_folder

    model_name = get_model_name(args.model_name, language_family=args.lang_family)
    local_model_name = model_name
    model_normpath = os.path.basename(os.path.normpath(model_name))
    if os.path.isdir(model_normpath):
        suffix = [i for i in os.listdir(model_normpath) if i.startswith("checkpoint")]
        if suffix:
            # if there are multiple, get the last checkpoint (sorted by name/num)
            local_model_name = os.path.join(model_normpath, sorted(suffix)[-1])
            print("Using checkpoint:", local_model_name)
    model = Wav2Vec2ForCTC.from_pretrained(local_model_name).to(device)
    processor = Wav2Vec2Processor.from_pretrained(model_name)

    normalized_ref = []
    paths = []
    if args.audio_folder:
        audio_paths = Path(args.audio_folder).rglob("*.[wm][ap][v3]")  # wav or mp3
        for audio_fname in audio_paths:
            if args.audio_folder == args.transcription_folder:
                reference_fname = f"{os.path.splitext(audio_fname)[0]}.txt"
            else:
                reference_fname = os.path.join(
                    args.transcription_folder,
                    f"{os.path.splitext(os.path.basename(audio_fname))[0]}.txt",
                )
            # proceed only if there's a reference file as well
            if os.path.isfile(reference_fname):
                # load the normalized reference file
                normalized_ref.append(
                    file_to_string(
                        reference_fname, word_separator=args.word_delimiter_reference
                    )
                )
                paths.append(audio_fname)
    else:
        # otherwise just append the single example provided
        paths.append(args.wav)
        # load the normalized reference file
        normalized_ref.append(file_to_string(args.ref, args.word_delimiter_reference))

    # iterate through the audio-reference pairs and align
    for transcript, audio_file in zip(normalized_ref, paths):
        # the output filename is in the following format: alignments_[audio_file_name_stem].lab
        alignments_filename = os.path.join(
            args.output_dir, f"alignments_{Path(audio_file).stem}.lab"
        )
        if os.path.exists(alignments_filename):
            print(f"{alignments_filename} already exists; will skip alignment.")
            continue
        print(f"Processing: {alignments_filename}")
        # convert transcript string to tokens
        with processor.as_target_processor():
            tokens = processor(transcript).input_ids
        # make sure the model is usable (i.e., there are no unknown characters in the tokens)
        if None in tokens:
            tokens_transcript_tuples = zip(transcript, tokens)
            tokens_transcript_tuples = filter(
                lambda i: i[1] is None, tokens_transcript_tuples
            )
            missing_chars = sorted(set([i[0] for i in tokens_transcript_tuples]))

            sys.exit(
                f"ERROR: Cannot use this pre-trained model ({model_name}) to obtain "
                "alignments because the following characters are missing from the pre-trained "
                f"model: {missing_chars}. Please either i) edit your transcript, ii) fine-tune "
                "the model, or iii) use a different model"
            )

        # load wav file
        waveform, _ = torchaudio.load(audio_file)
        # waveform, _ = librosa.load(audio_fname, sr=16000)
        try:
            emission = get_emissions(processor, model, device, waveform.squeeze())
        except RuntimeError as e:
            torch.cuda.empty_cache()
            # we get CUDA mem error for these large audio files, skip them for now
            print(f"CUDA mem issue, run on CPU: {audio_file}. Error: {e}")
            continue

        if args.show_plots_and_info:
            plt.imshow(emission.T, aspect="auto")
            plt.colorbar()
            plt.title("Frame-wise class probability")
            plt.xlabel("Time")
            plt.ylabel("Labels")
            plt.autoscale()
            plt.show()

        trellis = get_trellis(emission, tokens)

        if args.show_plots_and_info:
            # visualize the path. This should show a trace of high prob. crossing the matrix
            plt.imshow(trellis[1:, 1:].T, origin="lower")
            plt.annotate("- Inf", (trellis.size(1) / 5, trellis.size(1) / 1.5))
            plt.colorbar()
            plt.show()

        # traverse the trellis following the elements with high probability (backtrack)
        path = backtrack(trellis, emission, tokens)

        if args.show_plots_and_info:
            for p in path:
                print(p)

        plot_trellis_with_path(trellis, path)

        # Merge the labels
        segments = merge_repeats(path)
        if args.show_plots_and_info:
            for seg in segments:
                print(seg)

            plot_trellis_with_segments(
                trellis,
                segments,
                transcript,
                word_delimiter=args.word_delimiter_reference,
            )

        word_segments = merge_words(
            segments, word_delimiter=args.word_delimiter_reference
        )
        if args.show_plots_and_info:
            for word in word_segments:
                print(word)

        if args.show_plots_and_info:
            plot_alignments(
                trellis,
                segments,
                word_segments,
                waveform[0],
                args.word_delimiter_reference,
            )

        # Write the alignments to a .csv and (optionally) generate audio files for each word segment
        alignments = []
        for i in range(transcript.count(args.word_delimiter_reference) + 1):
            alignments.append(
                get_segment(
                    word_segment=word_segments[i],
                    output_folder=args.output_dir,
                    save_segments=args.save_word_segments,
                    sample_rate=16000,
                )
            )

        with open(alignments_filename, "w", encoding="utf-8") as fhandler:
            write = csv.writer(fhandler, delimiter=args.delimiter)

            write.writerow(["onset", "offset", "word"])  # header
            write.writerows(alignments)
