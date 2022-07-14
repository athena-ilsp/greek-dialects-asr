import os
import glob
import argparse
import shutil
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize
from itertools import chain
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import split_on_silence
from pyannote.audio.pipelines import VoiceActivityDetection


def segment_audio_file(pipeline, in_path, onset, offset, min_on, min_off, out_path, split_on_sil):
    """
    Segments an audio file into sentences based on voice activity.
    @pipeline: the VoiceActivityDetection pipeline
    @in_path: the full audio file path or a folder that contains wav files
    @onset: onset activation threshold
    @offset: offset activation threshold
    @min_on: remove speech regions shorter than that many seconds
    @min_off: fill non-speech regions shorter than that many seconds
    @out_path: the output folder, where the segmented audio files will be saved
    @split_on_sil: whether to further split on silence. It's False by default. TODO: Remove when it becomes redundant
    """
    # `vad` is a pyannote.core.Annotation instance containing speech regions
    vad = pipeline(in_path)
    # take the filename w/o the extension
    aud_name = Path(in_path).stem

    # Create output folder if it does not exist.
    out_folder = os.path.join(out_path, f"{aud_name}_{onset}_{offset}_{min_on}_{min_off}")
    os.makedirs(out_folder, exist_ok=True)

    # copy the reference file to the segmented wav folder
    reference_file = in_path.replace('wav', 'txt')
    if os.path.isfile(reference_file):
        with open(reference_file, encoding='utf-8') as fhandler:
            file_content = fhandler.read()
            # split new lines and tokenize content
            sentences = [line.split('\n') for line in sent_tokenize(file_content)]

        # flatten list and remove empty lines
        sentences = [s for s in chain.from_iterable(sentences) if s]
        number_of_sentences = len(sentences)
        print(f'Number of expected sentences: {number_of_sentences}')
        shutil.copyfile(reference_file, os.path.join(out_folder, f"{aud_name}_{number_of_sentences}sentences.txt"))

    for i, segment in enumerate(vad.itersegments()):
        start_time = segment.start * 1000 # in milliseconds
        end_time = segment.end * 1000
        seg_audio = AudioSegment.from_wav(in_path)
        seg_audio = seg_audio[start_time:end_time]
        chunk_name = os.path.join(out_folder, f"{aud_name}_{i}.wav")
        print ("exporting", chunk_name)
        seg_audio.export(chunk_name, format="wav")

    if split_on_sil:
        silence_segmentation(audio_fname=aud_name, out_path=out_path, segmented_audio=seg_audio)

def silence_segmentation(audio_fname, out_path, segmented_audio, min_silence_len=200, silence_threshold=-40):
    """ Helper function that segments based on silence """
    #reading from audio wav file
    # spliting audio files
    audio_chunks = split_on_silence(segmented_audio, min_silence_len=min_silence_len, silence_thresh=silence_threshold)

    # Create output folder if it does not exist.
    out_folder = os.path.join(out_path, f"{audio_fname}_{min_silence_len}_{silence_threshold}")
    os.makedirs(out_folder, exist_ok=True)

    # iterate over the output list
    for i, chunk in enumerate(audio_chunks):
        print(i, " ",chunk)
        chunk_name = f"{out_folder}{audio_fname}_{i}.wav"
        chunk.export(chunk_name, format="wav")

def initiate_pipeline(onset, offset, min_on, min_off):
    """ Initiates the voice acitivy detection pipeline that will be used for all audio files """
    pipe = VoiceActivityDetection(segmentation="pyannote/segmentation")
    hyperparams = {
        "onset": onset,
        "offset": offset,
        # remove speech regions shorter than that many seconds.
        "min_duration_on": min_on,
        # fill non-speech regions shorter than that many seconds.
        "min_duration_off": min_off
    }
    pipe.instantiate(hyperparams)
    return pipe

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to segment audio based on pyannote.')
    parser.add_argument('--in_path', '-i', help='Audio input path', type=str, required=True, \
        default='/data/scratch/kosmas/filotis_studio_rec/R_04_NK9dIF.wav')
        # 'R_05_9G75fk.wav' 'R_10_n5WzHj.wav' 'R_12_xoVY9q.wav' 'R_12_xoVY9q.wav'
    parser.add_argument('--onset', '-on', default = 0.8, help='Onset activation threshold', type=float)
    parser.add_argument('--offset', '-of', default = 0.9, help='Offset activation threshold', type=float)
    parser.add_argument('--min_on', '-mon', default = 0.0, \
        help='Remove speech regions shorter than that many seconds (eg. 0.1 = 100 millisec)', type=float)
    parser.add_argument('--min_off', '-moff', default = 0.1, \
        help='Fill non-speech regions shorter than that many seconds (eg. 0.1 = 100 millisec)', type=float)
    parser.add_argument('--out_path', '-o', default= "./output", help='Path to save output segments', type=str)
    parser.add_argument('--silence-split', '-sil', default=False, action='store_true',\
         help='Whether to further split the audio based on silence')
    args = parser.parse_args()

    # if in_path is a wav file wav_list will contain only that, otherwise look for all wav files in that folder
    wav_list = glob.glob(os.path.join(args.in_path, "*.wav")) if ".wav" not in args.in_path else [args.in_path]
    print(wav_list)
    pipe_line = initiate_pipeline(onset=args.onset, offset=args.offset, min_on=args.min_on, min_off=args.min_off)
    for path in wav_list:
        segment_audio_file(pipeline=pipe_line, in_path=args.in_path, onset=args.onset, offset=args.offset, \
            min_on=args.min_on, min_off=args.min_off, out_path=args.out_path, split_on_sil=args.silence_split)

