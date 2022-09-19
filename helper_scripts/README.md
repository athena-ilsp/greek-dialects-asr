# Helper scripts to pre-process the audio files

## Convert all files in a folder to 16kHz mono

Copy the `convert_to_16kHz.sh` file inside the folder that contains .wav audio files and run the script: 

`bash convert_to_16kHz.sh`

It will automatically check if an audio file's sample rate is 16kHz, and if not, it will convert it.

## Get audio file durations

To get all audio file durations, use the `get_file_durations.sh` script. You can provide a specific folder as a first argument, otherwise the script will look for .wav files in the current folder. Last, the script outputs the durations on the screen; if you want them in a file isntead, redirect the output. E.g.:

`bash get_file_durations.sh /data/scratch/filotis/studio_xanthis_16kHz.sh > studio_duration.csv`

The .csv file will contain one column with the audio path, and one with the audio duration in seconds:

```csv
/data/scratch/filotis/studio_xanthis_16kHz/D_01_speakers_xoVY9q_n5WzHj.wav,273.903188
/data/scratch/filotis/studio_xanthis_16kHz/D_02_speakers_xoVY9q_n5WzHj.wav,301.450188
/data/scratch/filotis/studio_xanthis_16kHz/D_03_speakers_xoVY9q_n5WzHj.wav,263.029875
/data/scratch/filotis/studio_xanthis_16kHz/D_04_speakers_xoVY9q_n5WzHj.wav,262.884750
/data/scratch/filotis/studio_xanthis_16kHz/D_05_speakers_xoVY9q_n5WzHj.wav,412.456062
/data/scratch/filotis/studio_xanthis_16kHz/D_06_speakers_xoVY9q_n5WzHj.wav,324.597562
/data/scratch/filotis/studio_xanthis_16kHz/D_07_speakers_xoVY9q_n5WzHj.wav,318.287562
/data/scratch/filotis/studio_xanthis_16kHz/D_08_speakers_xoVY9q_n5WzHj.wav,217.765437
/data/scratch/filotis/studio_xanthis_16kHz/D_09_speakers_xoVY9q_n5WzHj.wav,367.130688
/data/scratch/filotis/studio_xanthis_16kHz/D_10_speakers_xoVY9q_n5WzHj.wav,195.141938
```
