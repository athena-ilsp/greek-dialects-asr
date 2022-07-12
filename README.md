# Speech-to-text

Speech-to-text solutions for low-resourced languages using wav2vec 

## Audio segmentation

```
python audio_segmentation_vad.py -h
```

```
usage: audio_segmentation_vad.py [-h] --in_path IN_PATH [--onset ONSET] [--offset OFFSET] [--min_on MIN_ON] [--min_off MIN_OFF] [--out_path OUT_PATH] [--silence-split]

Script to segment audio based on pyannote.

optional arguments:
  -h, --help            show this help message and exit
  --in_path IN_PATH, -i IN_PATH
                        Audio input path
  --onset ONSET, -on ONSET
                        Onset activation threshold
  --offset OFFSET, -of OFFSET
                        Offset activation threshold
  --min_on MIN_ON, -mon MIN_ON
                        Remove speech regions shorter than that many seconds (eg. 0.1 = 100 millisec)
  --min_off MIN_OFF, -moff MIN_OFF
                        Fill non-speech regions shorter than that many seconds (eg. 0.1 = 100 millisec)
  --out_path OUT_PATH, -o OUT_PATH
                        Path to save output segments
  --silence-split, -sil
                        Whether to further split the audio based on silence
```