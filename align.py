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
import json
import os
from dataclasses import dataclass

import IPython
import matplotlib.pyplot as plt
import torch
import torchaudio
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from text_normalizer import normalize_txt


def parse_arguments():
    """helper script to parse arguments"""
    parser = argparse.ArgumentParser(
        description="Align a reference file and a corresponding wav file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="comodoro/wav2vec2-xls-r-300m-west-slavic-cv8",
        help="A hugging face pre-trained model.\
            Alternative model: classla/wav2vec2-xls-r-parlaspeech-hr",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="A seed for torch randomizer"
    )
    parser.add_argument(
        "--cuda", action="store_true", default=False, help="Use the GPU when available"
    )
    parser.add_argument(
        "--sample-rate", "-sr", default=16000, help="The wav audio file sample rate"
    )
    parser.add_argument(
        "--vocab-json-file",
        default="./vocab-west-slavic.json",
        type=str,
        help="The vocab.json file of the model containing all characters",
    )
    parser.add_argument(
        "--wav",
        default="/data/scratch/filotis/web_voice_collection/16000/selma_fil42_1652106524207.wav",
        type=str,
        help="the audio file that will be aligned",
    )
    parser.add_argument(
        "--ref",
        default="/data/scratch/filotis/web_voice_collection/16000/selma_fil42_1652106524207.txt",
        type=str,
        help="The reference txt file with the transcription",
    )
    parser.add_argument(
        "--word-delimiter", default=" ", help="The word delimiter token.",
    )
    parser.add_argument(
        "--output_dir",
        default="aligned_segments",
        help="The output dir containing all word segments",
    )
    return parser.parse_args()


"""def load_dict_tokens(vocab_json_file, add_missing_characters=False, save_updates=False):
    ""
    Create or load a dict with the vocabulary tokens
    ""
    with open(vocab_json_file, "r", encoding="utf-8") as jhandler:
        vocab_dict = json.load(jhandler)

    updates_ocurred = False
    if add_missing_characters:
        for char in ["ǽ", "ņ", "ǘ"]:
            if char not in vocab_dict:
                updates_ocurred = True
                vocab_dict[char] = len(vocab_dict)

    if save_updates and updates_ocurred:
        with open(vocab_json_file, "w", encoding="utf-8") as jhandler:
            jhandler.write(json.dumps(vocab_dict, indent=2))

    return vocab_dict"""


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
        x0 = ratio * word.start
        x1 = ratio * word.end
        ax2.axvspan(x0, x1, alpha=0.1, color="red")
        ax2.annotate(f"{word.score:.2f}", (x0, 0.8))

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


def display_segment(i, output_folder, sample_rate=16000):
    """Display the aligned segment.
    A trick to embed the resulting audio to the generated file.
    `IPython.display.Audio` has to be the last call in a cell,
    and there should be only one call par cell."""
    ratio = waveform.size(1) / (trellis.size(0) - 1)
    word = word_segments[i]
    x0 = int(ratio * word.start)
    x1 = int(ratio * word.end)
    filename = os.path.join(output_folder, f"{i}_{word.label}.wav")
    print(
        f"{word.label} ({word.score:.2f}): {x0 / sample_rate:.3f} - {x1 / sample_rate:.3f} sec"
    )
    segment = waveform[:, x0:x1]
    torchaudio.save(filename, segment, sample_rate)
    return IPython.display.Audio(segment.numpy(), rate=sample_rate)


def transcribe(processor, model, device, waveform):
    """transcribe an audio array"""
    inputs = processor(
        waveform[0, :], sampling_rate=16_000, return_tensors="pt", padding=True
    ).to(device)
    with torch.no_grad():
        logits = model(
            inputs.input_values,
            attention_mask=inputs.attention_mask
            if "attention_mask" in inputs
            else None,
        ).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted_ids)


def get_emissions(processor, model, device, waveform):
    """transcribe an audio array"""
    """ simple way:
        with torch.inference_mode():
            emissions = model(waveform.to(device))
            emissions = torch.log_softmax(emissions.logits, dim=-1)
        return emissions[0].cpu().detach()
    """
    inputs = processor(
        waveform[0, :], sampling_rate=16_000, return_tensors="pt", padding=True
    ).to(device)
    with torch.inference_mode():
        emissions = model(waveform.to(device))
        logits = model(
            inputs.input_values,
            attention_mask=inputs.attention_mask
            if "attention_mask" in inputs
            else None,
        ).logits
        emissions = torch.log_softmax(logits, dim=-1)  # or argmax
    return emissions[0].cpu().detach()


if __name__ == "__main__":
    args = parse_arguments()

    # dictionary = load_dict_tokens(vocab_json_file=args.vocab_json_file)
    # print(dictionary)

    torch.random.manual_seed(args.seed)
    device = torch.device(
        "cpu" if not (args.cuda and torch.cuda.is_available()) else "cuda:0"
    )

    local_model_name = args.model_name
    if os.path.isdir(local_model_name):
        suffix = [i for i in os.listdir(local_model_name) if i.startswith("checkpoint")]
        if suffix:
            # if there are multiple, get the last checkpoint
            local_model_name = os.path.join(local_model_name, suffix[-1])
            print("Using checkpoint:", local_model_name)
    model = Wav2Vec2ForCTC.from_pretrained(local_model_name).to(device)
    processor = Wav2Vec2Processor.from_pretrained(args.model_name)

    # load and normalize the reference file
    transcript = normalize_txt(args.ref)
    # convert transcript string to tokens
    with processor.as_target_processor():
        tokens = processor(transcript).input_ids
    print(tokens, transcript)

    # load wav file
    waveform, _ = torchaudio.load(args.wav)
    # print(transcribe(processor, model, device, waveform.squeeze()))
    emission = get_emissions(processor, model, device, waveform.squeeze())
    predicted_transcript = processor.batch_decode(emission)
    print(predicted_transcript, "PREDICTED")
    # print(type(emission), emission.size())
    
    test_working_example = True
    if test_working_example:
        SPEECH_FILE = torchaudio.utils.download_asset(
            "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
        )
        SPEECH_FILE = '/home/ctsoukala/vosk-server/websocket/test16k.wav'
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        model = bundle.get_model().to(device)
        labels = bundle.get_labels()
        with torch.inference_mode():
            waveform, _ = torchaudio.load(SPEECH_FILE)
            emissions, _ = model(waveform.to(device))
            emissions = torch.log_softmax(emissions, dim=-1)
        emission = emissions[0].cpu().detach()

        print(type(emission), emission.size())
        transcript = "one zero zero zero one nine oh two one oh zero one eight zero three".upper()
        print(labels)
        dictionary = {c: i for i, c in enumerate(labels)}
        # replace pipe with space
        dictionary[" "] = dictionary["|"]
        del dictionary["|"]
        tokens = [dictionary[c] for c in transcript]
        print(list(zip(transcript, tokens)))

    plt.imshow(emission.T, aspect="auto")
    plt.colorbar()
    plt.title("Frame-wise class probability")
    plt.xlabel("Time")
    plt.ylabel("Labels")
    plt.autoscale()
    plt.show()

    trellis = get_trellis(emission, tokens)

    # visualize the path. This should show a trace of high prob. crossing the matrix
    plt.imshow(trellis[1:, 1:].T, origin="lower")
    plt.annotate("- Inf", (trellis.size(1) / 5, trellis.size(1) / 1.5))
    plt.colorbar()
    plt.show()

    # traverse the trellis following the elements with high probability (backtrack)
    path = backtrack(trellis, emission, tokens)
    for p in path:
        print(p)

    plot_trellis_with_path(trellis, path)

    # Merge the labels
    segments = merge_repeats(path)
    for seg in segments:
        print(seg)

    plot_trellis_with_segments(
        trellis, segments, transcript, word_delimiter=args.word_delimiter
    )

    word_segments = merge_words(segments, word_delimiter=args.word_delimiter)
    for word in word_segments:
        print(word)

    plot_alignments(trellis, segments, word_segments, waveform[0], args.word_delimiter)

    os.makedirs(args.output_dir, exist_ok=True)
    # Generate the audio for each segment
    for i in range(transcript.count(args.word_delimiter) + 1):
        display_segment(i, output_folder=args.output_dir)
