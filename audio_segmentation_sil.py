import os
from pydub import AudioSegment
from pyannote.audio.pipelines import VoiceActivityDetection

pipeline = VoiceActivityDetection(segmentation="pyannote/segmentation")

onset = 0.8
offset = 0.9

HYPER_PARAMETERS = {
    # onset/offset activation thresholds
    #   "onset": 0.5, "offset": 0.5,
    "onset": onset, "offset": offset,
    # remove speech regions shorter than that many seconds.
    "min_duration_on": 0.0,
    # fill non-speech regions shorter than that many seconds.
    "min_duration_off": 0.5
}

# pipeline.instantiate(HYPER_PARAMETERS)

# aud_path = '/Users/kosmaskritsis/Downloads/STUDIO_ilsp_filotis/R_05_9G75fk.wav'
aud_path = '/Users/kosmaskritsis/Downloads/STUDIO_ilsp_filotis/R_04_NK9dIF.wav'
# aud_path = '/Users/kosmaskritsis/Downloads/STUDIO_ilsp_filotis/R_10_n5WzHj.wav'
# aud_path = '/Users/kosmaskritsis/Downloads/STUDIO_ilsp_filotis/R_12_xoVY9q.wav'
# aud_path = '/data/scratch/kosmas/filotis_studio_rec/R_12_xoVY9q.wav'
# vad = pipeline("audio.wav")



vad = pipeline(aud_path)
# `vad` is a pyannote.core.Annotation instance containing speech regions


aud_name = aud_path.split('/')[-1].split('.')[0]

# Create output folder if it does not exist.
out_folder = "../filotis_segments/{0}_{1}_{2}/".format(aud_name,onset,offset)
try:
    os.makedirs(out_folder) # creating a folder named chunked
except:
    pass



for i, segment in enumerate(vad.itersegments()):
    print(segment)
    print(segment.start) # start (float) – interval start time, in seconds.
    print(segment.end) # end (float) – interval end time, in seconds.


    t1 = segment.start * 1000 #Works in milliseconds
    t2 = segment.end * 1000
    newAudio = AudioSegment.from_wav(aud_path)
    newAudio = newAudio[t1:t2]
    
    

    # out_file = out_folder + aud_name + chunk_name

    chunk_name = out_folder + aud_name + "{0}.wav".format(i) 
    # out_file = out_folder + aud_name + chunk_name
    print ("exporting", chunk_name) 
    newAudio.export(chunk_name, format="wav") #Exports to








#Importing library and thir function
from pydub import AudioSegment
from pydub.silence import split_on_silence

#reading from audio mp3 file
# sound = AudioSegment.from_mp3("https://cdn.codespeedy.com/content/Audio/song_with_silence.mp3")

#reading from audio wav file
sound = AudioSegment.from_wav(aud_path)

min_silence_len = 200
silence_thresh = -40

# spliting audio files
audio_chunks = split_on_silence(sound, min_silence_len=min_silence_len, silence_thresh=silence_thresh )

# Create output folder if it does not exist.
out_folder = "../filotis_segments/{0}_{1}_{2}/".format(aud_name,min_silence_len,silence_thresh)
try:
    os.makedirs(out_folder) # creating a folder named chunked
except:
    pass


#loop is used to iterate over the output list
for i, chunk in enumerate(audio_chunks):
    print(i, " ",chunk)
    # output_file = "https://cdn.codespeedy.com/content/Audio/output/chunk{0}.mp3".format(i)
    # print("Exporting file", output_file)
    # chunk.export(output_file, format="mp3")
    chunk_name = out_folder + aud_name + "_{0}.wav".format(i)
    chunk.export(chunk_name, format="wav")
    

# chunk files saved as Output






# https://python.tutorialink.com/how-can-i-split-an-audio-file-into-multiple-audio-wav-files-from-folder/
# https://stackoverflow.com/questions/37999150/how-to-split-a-wav-file-into-multiple-wav-files
# https://stackoverflow.com/questions/51622865/break-up-a-wav-file-by-timestamp
# https://stackoverflow.com/questions/51060460/split-wav-file-in-python-with-different-start-and-end-duration




# https://walczak.org/2019/02/automatic-splitting-audio-files-silence-python/
# https://github.com/ngbala6/Audio-Processing/blob/master/Silence-Remove/example.py
# https://github.com/ngbala6/Audio-Processing
# https://ngbala6.medium.com/audio-processing-and-remove-silence-using-python-a7fe1552007a
# https://www.codespeedy.com/split-audio-files-using-silence-detection-in-python/
# https://huggingface.co/pyannote/segmentation
# https://huggingface.co/pyannote
# https://www.geeksforgeeks.org/python-speech-recognition-on-large-audio-files/https://stackoverflow.com/questions/64153590/audio-signal-split-at-word-level-boundary
# https://stackoverflow.com/questions/64153590/audio-signal-split-at-word-level-boundary
# https://alphacephei.com/vosk/
# https://www.google.com/search?q=long+speech+audio+segmentation+to+sentence+python&client=firefox-b-d&ei=ftzAYrOlDIjxsAfnvIXQBg&ved=0ahUKEwiz3NKjtdv4AhWIOOwKHWdeAWoQ4dUDCA0&uact=5&oq=long+speech+audio+segmentation+to+sentence+python&gs_lcp=Cgdnd3Mtd2l6EAM6BwgAEEcQsAM6BQghEKABOgcIIRAKEKABSgQIQRgASgQIRhgAUKwNWL8UYJEWaAJwAXgAgAF3iAHKBJIBAzMuM5gBAKABAcgBA8ABAQ&sclient=gws-wiz
