#!/bin/bash
# use this to allow .WAV along with .wav
shopt -s nocaseglob
# provide the audio folder as the first argument
input_folder=$1

for i in $(find "$input_folder" -name "*.wav"); do
	echo $i
    srate="$(soxi -r $i)"
	channels="$(soxi -c $i)"
	# if the sample rate isn't 16kHz, convert
	if [[ "$srate" != "16000" ]] || [[ "$channels" != "1" ]]
	then
		tmp_fname="$i.BK.wav"
		ffmpeg -y -i $i -ac 1 -ar 16000 $tmp_fname
		mv $tmp_fname $i
	fi
done
