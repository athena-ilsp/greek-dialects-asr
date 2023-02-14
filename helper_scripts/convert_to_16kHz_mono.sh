#!/bin/bash

output_folder="16000"

mkdir -p $output_folder

for i in *wav; do 
        srate="$(soxi -r $i)"
	if [[ "$srate" != "16000" ]]
	then
		echo $i ;
		ffmpeg -y -i $i -ac 1 -ar 16000 $output_folder/$i
		mv $output_folder/$i $i
	fi
done

rm -rf $output_folder
