# -*- coding: utf-8 -*- #

import itertools
import argparse
import re
import IPython
import librosa
import matplotlib.pyplot as plt
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from dataclasses import dataclass
from pathlib import Path


parser = argparse.ArgumentParser("Align a reference file and a corresponding wav file")
parser.add_argument(
    "--model_name",
    type=str,
    default="comodoro/wav2vec2-xls-r-300m-west-slavic-cv8",
    help="A hugging face pre-trained model. Alternative model: classla/wav2vec2-xls-r-parlaspeech-hr",
)
parser.add_argument("--seed", type=int, default=0, help="A seed for torch randomizer")
parser.add_argument(
    "--gpu", action="store_true", default=False, help="Use the GPU when available"
)
parser.add_argument(
    "--sample_rate", "-sr", default=16000, help="The wav audio file sample rate"
)
parser.add_argument(
    "--corpus_path",
    type=str,
    help="All the txt reference files of the corpus",
    default="/data/scratch/filotis/studio/",
)
parser.add_argument(
    "--wav",
    default="/home/ctsoukala/transformers/audio_files/R_01_NK9dIF.wav",
    type=str,
    help="the audio file that will be aligned",
)
args = parser.parse_args()

# matplotlib.rcParams['figure.figsize'] = [16.0, 4.8]
torch.random.manual_seed(args.seed)
device = torch.device(
    "cpu" if not (args.gpu and torch.cuda.is_available()) else "cuda:0"
)

# bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
# model = bundle.get_model().to(device)
# labels = bundle.get_labels()


def split_word(sentence):
    """
    splits a sentence into characters
    @sentence: a string
    """
    return list(sentence)


CHARS_TO_REMOVE = "[\,\?\.\!\-\;\:\/\"\“\„\%\”\�\–'\`\«\»\(\)\—\’\…\³'̌]"

CHARS = {
    "ü": "ue",
    "ö": "oe",
    "ï": "i",
    "ë": "e",
    "ã": "a",
    "à": "á",
    "ø": "o",
    "å": "ó",
    "î": "i",
    "ñ": "ň",
    "ç": "s",
    "ć": "č",
    "þ": "t",
    "ß": "ss",
    "ę": "en",
    "ą": "an",
    "æ": "ae",
}

MONTHS = {
    1: "Ocák",
    2: "Šubát",
    3: "Mart",
    4: "Nisán",
    5: "Májs",
    6: "Hazyrán",
    7: "Temmýz",
    8: "Agustós",
    9: "Ejlǘl",
    10: "Ekím",
    11: "Kásym",
    12: "Aralýk",
}


def date_translator(sentence):
    """
    regular expression that matches the month (second digit) of a date the following 4 formats:
    dd-mm-yyyy, dd-mm-yy, dd/mm/yyyy, dd/mm/yy.
    @sentence: a sentence string, e.g.: "When was that? On 21/05/11, 21-09-1991, 12/05/2010 or 12-04-33?"
    """
    # if there is a match, it returns tuples of the seperator together with the month, e.g.: [('/', '05', '/'), ('-', '09', '-')]
    match = re.findall(r"\d{2}(\-|\/)(\d{2})(\-|\/)\d{2}(?:\d{2})?", sentence)
    if match:
        for month in match:
            # for each match, replace the month digit with its literal
            sentence = sentence.replace(
                f"{''.join(month)}", f"{month[0]}{MONTHS[int(month[1])]}{month[2]}"
            )
    return sentence


def replace_chars(sentence):
    """
    replaces certain accented characters (from dict CHARS) in a string
    @sentence: sentence string
    """
    result = ""
    for character in sentence:
        new = CHARS[character] if character in CHARS else character
        result += new

    return result


def normalize_sentence(sentence):
    """
    Normalize a string by lowercasing all letters,
    removing special chars, and replacing accented ones
    @sentence: a sentence string
    """
    sentence = sentence.replace("\n", "").lower()  # or replace with . ?
    sentence = date_translator(sentence=sentence)
    sentence = re.sub(CHARS_TO_REMOVE, " ", sentence)
    sentence = replace_chars(sentence)
    sentence = " ".join([char for char in sentence.split(" ") if char != ""])
    return sentence


def collect_references_from_path(reference_path):
    """
    Helper function that loops through a directory and looks for
    reference txt files. It returns a list of all normalized text
    @txt_path: path to reference files
    """
    ref_list = []
    reference_files = Path(reference_path).rglob("*.txt")
    for ref in reference_files:
        with open(ref, "r", encoding="utf-8") as file:
            ref_list.append(normalize_sentence(file.read()))
    return ref_list


references = collect_references_from_path(reference_path=args.corpus_path)

model = Wav2Vec2ForCTC.from_pretrained(args.model_name).to(device)
# tokenizer = Wav2Vec2CTCTokenizer.from_pretrained("./", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
# processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
processor = Wav2Vec2Processor.from_pretrained(args.model_name)

with torch.inference_mode():
    waveform, sampling_rate = librosa.load(args.wav, sr=16000)

    inputs = processor(
        [waveform], sampling_rate=16_000, return_tensors="pt", padding=True
    ).to(device)

    logits = model(inputs.input_values, attention_mask=inputs.attention_mask).logits
    predicted_ids = torch.log_softmax(logits, dim=-1)  # torch.argmax(logits, dim=-1)
    # prediction = processor.batch_decode(predicted_ids)
    # emission = predicted_ids
    emission = predicted_ids[0].cpu().detach()

transcript = "Na isój düņó íma türlǘ türlǘ hálove Na isój düņó íma türlǘ türlǘ hálove i sǽkotri si zno tógavokne hála. Ja at kak so som radíl, ne som vídaval húbava déne. Na beš jašindá so upári sas parlívo vódo pa cǽlo snágoso. Daktórjeto mi itagýne velího, néma hilǽče za da mo izgovǿt, velího mi še mrøm, alá faf Seleník mi nájdaho lǽka i kurtelísa so. Tamám so izgoví ad upárenoto razbalǽh so pak huzlý na sekis jašindá. Pak mo atkáraho na Seleník i itám sedǽšo mlógo godíny pa astanéne. Dvaš kerét mi pak daktórjeto velího še mrøm, alá so i dvášto kurtalísa. Na on sekís jašindá atída da so účem na Seleník, ištášo da stánom avkátin, alá na mažý da dóvaršom mečítete, óti ad múček ímom faf ačíse annók hastalýka i na móžom da vídem húbe. Na irmí bir so vórna at Seleník, alá be itám zagálil annó mómo, pak tja na ištášo níta da mo glǿda. Za to ja zafáti her akšám da píjem durgý da záspem apít. Azám atfóri annó kavenǿ, alá na rábatæšo játse. Čétri godíny sétna je zatvóri. Éšte béšo ne zatvárel dükǽnate, agýta so ažóni. Spazná annó mómo ad Aglinána, zagálihme so i ažónihme so. Agýta so ažónihme, namǽhme nagadéno kóšto. Annó godíno sedǽhme faf annó hadajó. Segána ímame dve déti, annó mómiče na tri godíny i annó kópelče na annó godíno. Síčkoso ta no je tamám, akú si ja imǽšo annó rábato. Alá némom rábato, ne óti na íštom da rábatem, alá óti paradí hastalýkase faf ačíse na móžom da právem kakvó še da je rábato. Žanána na móža da rábati, óti íma dve déti da kúti. I atkák némame rábato, némame ni parý. Le žóganek vídem mólem go da mi nájde annó rábato da móžom da je právem, alá mi vrítsi pamágot le sas ustána. Alá kaná da prajš, atkák cæl hükümét na móža da mo kladé na annó rábato, insános še mi nájdot rábato? Pak da víkom šǘker, mlózi insán mi pamágot, alá ja íštom ní kotrí da mi na pamága, alá da si nájdom rábato. Za móne mi so hič na adbáve, za dečjána i za žanóno bérom kahór. Néma po parátiko rábato ad fukaralýkase na isój düņó, da íšte déteno annó garidáki, annó čokoláto i ty da némaš parý da mu kúpiš, da némot prǽsno dečjána i ty da zímaš na ødǘnč parý za da gi na astájš pres prǽsno, da íšte žanána da íde sas drúgy komšújky na pazáre da kúpi drípy dečǿmne i ty da némaš parý da ji dadéš. Daktóron da písava lǽka dečǿmne i ty da némaš parý da gi kúpiš. Tamám vǽravom ta íma i po betér ad fukaralýkase, alá je ne hič koláj da kútiš dve déti i da némaš fránka faf ǧübǿto. Naj golǽmyjen mi düšmánin danó na prekárava, kaknása ja prekára da isǽ."
transcript = normalize_sentence(transcript)

alphabet_characters = [split_word(phrase) for phrase in references]
assert list(references) != alphabet_characters
labels = set(list(itertools.chain(*alphabet_characters)))
dictionary = {c: i for i, c in enumerate(labels)}

tokens = [dictionary[c] for c in transcript]
# print(list(zip(transcript, tokens)))

plt.imshow(emission.T, aspect="auto")
plt.colorbar()
plt.title("Frame-wise class probability")
plt.xlabel("Time")
plt.ylabel("Labels")
plt.autoscale()
plt.show()


def get_trellis(emission, tokens, blank_id=0):
    """Compares emission (prediction) to transcript tokens (ground truth)"""
    num_frame = emission.size(0)
    num_tokens = len(tokens)

    # Trellis has extra diemsions for both time axis and tokens.
    # The extra dim for tokens represents <SoS> (start-of-sentence)
    # The extra dim for time axis is for simplification of the code.
    trellis = torch.full((num_frame + 1, num_tokens + 1), -float("inf"))
    trellis[:, 0] = 0
    for t in range(num_frame):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            trellis[t, :-1] + emission[t, tokens],
        )
    return trellis


trellis = get_trellis(emission, tokens)

plt.imshow(trellis[1:, 1:].T, origin="lower")
plt.annotate("- Inf", (trellis.size(1) / 5, trellis.size(1) / 1.5))
plt.colorbar()
plt.show()


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


def backtrack(trellis, emission, tokens, blank_id=0):
    # Note:
    # j and t are indices for trellis, which has extra dimensions
    # for time and tokens at the beginning.
    # When refering to time frame index `T` in trellis,
    # the corresponding index in emission is `T-1`.
    # Similarly, when refering to token index `J` in trellis,
    # the corresponding index in transcript is `J-1`.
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


path = backtrack(trellis, emission, tokens)
print(path)


def plot_trellis_with_path(trellis, path):
    # To plot trellis with path, we take advantage of 'nan' value
    trellis_with_path = trellis.clone()
    for i, p in enumerate(path):
        trellis_with_path[p.time_index, p.token_index] = float("nan")
    plt.imshow(trellis_with_path[1:, 1:].T, origin="lower")


plot_trellis_with_path(trellis, path)
plt.title("The path found by backtracking")
plt.show()

# Merge the labels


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


segments = merge_repeats(path)
for seg in segments:
    print(seg)


def plot_trellis_with_segments(trellis, segments, transcript):
    # To plot trellis with path, we take advantage of 'nan' value
    trellis_with_path = trellis.clone()
    for i, seg in enumerate(segments):
        if seg.label != "|":
            trellis_with_path[seg.start + 1 : seg.end + 1, i + 1] = float("nan")

    fig, [ax1, ax2] = plt.subplots(2, 1, figsize=(16, 9.5))
    ax1.set_title("Path, label and probability for each label")
    ax1.imshow(trellis_with_path.T, origin="lower")
    ax1.set_xticks([])

    for i, seg in enumerate(segments):
        if seg.label != "|":
            ax1.annotate(seg.label, (seg.start + 0.7, i + 0.3), weight="bold")
            ax1.annotate(f"{seg.score:.2f}", (seg.start - 0.3, i + 4.3))

    ax2.set_title("Label probability with and without repetation")
    xs, hs, ws = [], [], []
    for seg in segments:
        if seg.label != "|":
            xs.append((seg.end + seg.start) / 2 + 0.4)
            hs.append(seg.score)
            ws.append(seg.end - seg.start)
            ax2.annotate(seg.label, (seg.start + 0.8, -0.07), weight="bold")
    ax2.bar(xs, hs, width=ws, color="gray", alpha=0.5, edgecolor="black")

    xs, hs = [], []
    for p in path:
        label = transcript[p.token_index]
        if label != "|":
            xs.append(p.time_index + 1)
            hs.append(p.score)

    ax2.bar(xs, hs, width=0.5, alpha=0.5)
    ax2.axhline(0, color="black")
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_ylim(-0.1, 1.1)


plot_trellis_with_segments(trellis, segments, transcript)
plt.tight_layout()
plt.show()

# Merge words
def merge_words(segments, separator="|"):
    words = []
    i1, i2 = 0, 0
    while i1 < len(segments):
        if i2 >= len(segments) or segments[i2].label == separator:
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


word_segments = merge_words(segments)
for word in word_segments:
    print(word)


def plot_alignments(trellis, segments, word_segments, waveform):
    trellis_with_path = trellis.clone()
    for i, seg in enumerate(segments):
        if seg.label != "|":
            trellis_with_path[seg.start + 1 : seg.end + 1, i + 1] = float("nan")

    fig, [ax1, ax2] = plt.subplots(2, 1, figsize=(16, 9.5))

    ax1.imshow(trellis_with_path[1:, 1:].T, origin="lower")
    ax1.set_xticks([])
    ax1.set_yticks([])

    for word in word_segments:
        ax1.axvline(word.start - 0.5)
        ax1.axvline(word.end - 0.5)

    for i, seg in enumerate(segments):
        if seg.label != "|":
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
        if seg.label != "|":
            ax2.annotate(seg.label, (seg.start * ratio, 0.9))
    xticks = ax2.get_xticks()
    plt.xticks(xticks, xticks / args.sample_rate)
    ax2.set_xlabel("time [second]")
    ax2.set_yticks([])
    ax2.set_ylim(-1.0, 1.0)
    ax2.set_xlim(0, waveform.size(-1))


plot_alignments(
    trellis, segments, word_segments, waveform[0],
)
plt.show()


def display_segment(i):
    """Display the aligned segment. 
    A trick to embed the resulting audio to the generated file.
    `IPython.display.Audio` has to be the last call in a cell,
    and there should be only one call par cell."""
    ratio = waveform.size(1) / (trellis.size(0) - 1)
    word = word_segments[i]
    x0 = int(ratio * word.start)
    x1 = int(ratio * word.end)
    filename = f"_assets/{i}_{word.label}.wav"
    torchaudio.save(filename, waveform[:, x0:x1], args.sample_rate)
    print(
        f"{word.label} ({word.score:.2f}): {x0 / args.sample_rate:.3f} - {x1 / args.sample_rate:.3f} sec"
    )
    return IPython.display.Audio(filename)


# Generate the audio for each segment
print(transcript)
# IPython.display.Audio(args.wav)

display_segment(0)
display_segment(1)
