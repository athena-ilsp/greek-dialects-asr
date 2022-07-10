import os
import glob
from pydub import AudioSegment
from pyannote.audio.pipelines import VoiceActivityDetection
import argparse


def vad(in_path, thres_on, thres_off, min_on, min_off, out_path):
    pipeline = VoiceActivityDetection(segmentation="pyannote/segmentation")

    # onset = 0.5
    # offset = 0.8

    HYPER_PARAMETERS = {
        # onset/offset activation thresholds
        #   "onset": 0.5, "offset": 0.5,
        "onset": thres_on, "offset": thres_off,
        # remove speech regions shorter than that many seconds.
        "min_duration_on": min_on,
        # fill non-speech regions shorter than that many seconds.
        "min_duration_off": min_off
    }

    pipeline.instantiate(HYPER_PARAMETERS)

    # vad = pipeline("audio.wav")
    # `vad` is a pyannote.core.Annotation instance containing speech regions
    vad = pipeline(in_path)
    
    aud_name = in_path.split('/')[-1].split('.')[0]

    # Create output folder if it does not exist.
    # out_folder = "../filotis_segments/{0}_{1}_{2}/".format(aud_name,thres_on,thres_off)
    out_folder = out_path+"/{0}_{1}_{2}_{3}_{4}/".format(aud_name, thres_on, thres_off, min_on, min_off)

    try:
        os.makedirs(out_folder) # creating a folder named chunked
    except:
        pass

    for i, segment in enumerate(vad.itersegments()):
        # print(segment)
        # print(segment.start) # start (float) – interval start time, in seconds.
        # print(segment.end) # end (float) – interval end time, in seconds.


        t1 = segment.start * 1000 #Works in milliseconds
        t2 = segment.end * 1000
        newAudio = AudioSegment.from_wav(in_path)
        newAudio = newAudio[t1:t2]

        # out_file = out_folder + aud_name + chunk_name

        chunk_name = out_folder + aud_name + "_{0}.wav".format(i) 
        # out_file = out_folder + aud_name + chunk_name
        print ("exporting", chunk_name)
        newAudio.export(chunk_name, format="wav") #Exports to


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to segment audio based on pyannote.')
    parser.add_argument('--in_path', '-i', help='Audio input path', type=str, required=True)
    parser.add_argument('--thres_on', '-ton', default = 0.8, help='Path to text transcription files', type=float)
    parser.add_argument('--thres_off', '-tof', default = 0.9, help='Path to text transcription files', type=float)
    parser.add_argument('--min_on', '-mon', default = 0.0, help='Remove speech regions shorter than that many seconds. (eg. 0.1 = 100 millisec)', type=float)
    parser.add_argument('--min_off', '-moff', default = 0.1, help='Fill non-speech regions shorter than that many seconds (eg. 0.1 = 100 millisec)', type=float)
    parser.add_argument('--out_path', '-o', default= "./output", help='Path to save output sagments', type=str)
    
    args = parser.parse_args()
    in_path = args.in_path
    thres_on = args.thres_on
    thres_off = args.thres_off
    min_on = args.min_on
    min_off = args.min_off
    out_path = args.out_path

    wav_list = glob.glob(in_path+"*.wav")
    
    for path in wav_list:
        vad(path, thres_on, thres_off, min_on, min_off, out_path)