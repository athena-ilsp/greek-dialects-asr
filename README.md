# Speech-to-text

Speech-to-text solutions for low-resourced languages using wav2vec 

## Create a dataset

Given a path that contains the audio files (.wav or .mp3) and the corresponding reference files in .txt format, you can easily create a .csv dataset using the following script:

```python create_dataset.py -h```

```
usage: Script to create a dataset in a csv format in order to use it with the dataloader when fine-tuning a model [-h] 
--corpus-dir CORPUS_DIR --dataset-name DATASET_NAME
[--split-training-fraction SPLIT_TRAINING_FRACTION]
[--seed SEED]
[--encoding ENCODING] [--lang-code LANG_CODE] [--no-preprocessing]
[--no-lowercasing]

optional arguments:
  -h, --help            show this help message and exit
  --corpus-dir CORPUS_DIR
                        A path to the corpus containing the audio files (*.wav) and the respective reference files (*.txt). E.g., /data/scratch/filotis/studio/ on asimov
                        (default: None)
  --dataset-name DATASET_NAME
                        The csv name of the output dataset. If used together with --split-training-fraction, the prefix 'test' and 'training' will be added to the name.
                        (default: None)
  --split-training-fraction SPLIT_TRAINING_FRACTION
                        To split the dataset into training and test datasets,
                        choose a fraction for the training set split. If you
                        don't want to split the dataset at all, leave the
                        default '1.0' for the training fraction. (default:
                        1.0)
  --seed SEED           This is used for reproducability together with the
                        training fraction when splitting into training and
                        test sets (default: 42)
  --encoding ENCODING   Text file encoding. Use utf-8-sig for pomak, or utf-8
                        for other languages (default: utf-8-sig)
  --lang-code LANG_CODE
                        Language code; it is mainly needed for number/date
                        conversion. (default: pk)
  --no-preprocessing    Use this flag if the transcript is already preprocessed. The destination value is 
                        'preprocess' which, by default, is set to True. (default: True)
  --no-lowercasing      Use this flag to disable text lowercasing when pre-processing. The destination value is 
                        'lowercase' which, by default, is set to True. (default: True)
```

For instance:

```python create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv```

will output a csv file (pomak_web_voice_collection.csv) containing the pre-processed reference text and the physical path to the wav file.

If you use the --split-training-fraction option, it will output a test and a training set, with the prefixes `test_` and `training_`. For instance:

```python create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv --split-training-fraction 0.85```

will create a training set (`training_pomak_web_voice_collection.csv`) with 85% of the total audio segments, and a test set (`test_pomak_web_voice_collection`) with 15% of the segments.

The dataset files are in the following format:

```csv
sentence,path
hóǧena víka,/data/scratch/filotis/audio_segments/16000/R_78_NK9dIF_35.wav
alá agýna némom níta annók fránka,/data/scratch/filotis/audio_segments/16000/R_52_NK9dIF_13.wav
žábana flíza faf bunáren,/data/scratch/filotis/audio_segments/16000/R_08_n5WzHj_10.wav
da jé zǿmiš da só ažónite,/data/scratch/filotis/audio_segments/16000/R_04_n5WzHj_46.wav
níta nǽko drúgo rábato da právi,/data/scratch/filotis/audio_segments/16000/R_32_n5WzHj_45.wav
i dal je rábato i dečǿmne mu,/data/scratch/filotis/audio_segments/16000/R_25_xoVY9q_151.wav
```

In case the GPU cannot handle large audio segments when fine-tuning, you can add a duration cut-off threshold to only include audio segments that have a maximum duration (in seconds).
To add this option, use the `--cutoff-duration` flag. For instance, `--cutoff-duration 25` will exclude from the dataset audio segments that are longer than 25".

# How to create a dataset in other languages:

Some pre-processing steps that have to do with number/date processing are Pomak-specific at the moment. To use with a new language, make sure:

- You provide a new language code, e.g., `el` for greek: `--lang-code el`
- You provide the correct transcription file encoding (usually utf-8: `--encoding utf-8`)

Additionally, you might need to edit `text_normalizer.py`:
1. If you are interested in date conversion, add your language code to the `MONTHS` dict.
2. If you are interested in number conversion, make sure your language code exists under the `num2words` folder (e.g., `lang_EN.py` for English.). If it doesn't exist, you will need to create a new file and edit it according to the language rules. If the text normalizer script doesn't find the corresponding file, it will throw a warning letting you know that the numbers will *not* be converted.
3. If you want to simplify an alphabet (e.g., `ü -> u`, edit the `CHARS` dict)

Currently, the following characters are being removed during pre-processing:

```
[\[\,\?\.\!\-\;\:\/\"\“\„\%\”\�\–'\`\«\»\(\)\—\’\…\³'̌\•\]]
```

If you want to remove more characters (e.g., the hashtag), add it to `chars_to_ignore`.

If your transcription files have been preprocessed already, use the `--no-preprocessing` flag and they will be loaded as is.

## Fine-tune a model

To adapt a model on your own data, use the above generated csv dataset file and the fine_tune.py script:

```python fine_tune.py -h```

```
usage: Script to fine-tune a wav2vec model [-h] [--pretrained-model PRETRAINED_MODEL] [--output-model OUTPUT_MODEL] [--vocab-json-file VOCAB_JSON_FILE] [--word-delimiter-token WORD_DELIMITER_TOKEN] [--dataset-name DATASET_NAME] [--cuda]

optional arguments:
  -h, --help            show this help message and exit
  --pretrained-model PRETRAINED_MODEL
                        The model that will be fine-tuned (default: classla/wav2vec2-large-slavic-parlaspeech-hr)
  --output-model OUTPUT_MODEL
                        The name of the resulting fine-tuned model (default: ./wav2vec2-pomak-demo)
  --vocab-json-file VOCAB_JSON_FILE
                        The name of the vocabulary output file. (default: vocab.json)
  --word-delimiter-token WORD_DELIMITER_TOKEN
                        The token separating words. You might want to use a pipe instead of a space to make it more visible (default: |)
  --dataset-name DATASET_NAME
                        The file name of the .csv dataset containing the normalized reference text and the audio file path (default: None)
  --cuda                Whether to use the GPU (default: False)
```

For instance:

```python fine-tune --dataset-name pomak_web_voice_collection.csv```

If you want to train a different model, use the `--pretrained-model` flag:

```python fine-tune --pretrained-model facebook/wav2vec2-large-xlsr-53 --dataset-name pomak_web_voice_collection.csv --output-model ./pomak-wav2vec2-large-xlsr-53```

The default word delimiter token is the pipe. If you want to change it to a blank space, use this flag: ```---word-delimiter-token ' '```

To make use of the GPUs, use the ```--cuda``` flag.


## Align a .wav file to its reference text


```
python align.py -h
```

This script takes as input an audio file and its reference .txt file and outputs a tab-seperated file with the onset time (in seconds), offset (in seconds), and the aligned word.

```
usage: align.py [-h] [--model_name MODEL_NAME] [--no-cuda]
                [--sample-rate SAMPLE_RATE] [--wav WAV] [--ref REF]
                [--align-folder ALIGN_FOLDER]
                [--word-delimiter-reference WORD_DELIMITER_REFERENCE]
                [--output-dir OUTPUT_DIR] [--show-plots-and-info]
                [--save-segments]

Align a reference file and a corresponding wav file

optional arguments:
  -h, --help            show this help message and exit
  --model_name MODEL_NAME
                        A hugging face pre-trained model (local or
                        remote).Alternative model: classla/wav2vec2-xls-r-
                        parlaspeech-hr (default:
                        comodoro/wav2vec2-xls-r-300m-west-slavic-cv8)
  --no-cuda             Use this flag to run on CPUs only, even if a GPU is
                        available (default: False)
  --sample-rate SAMPLE_RATE, -sr SAMPLE_RATE
                        The wav audio file sample rate (default: 16000)
  --wav WAV             the audio file that will be aligned (default: None)
  --ref REF             The reference txt file with the transcription
                        (default: None)
  --align-folder ALIGN_FOLDER
                        Path to a folder containing multiple .wav files and
                        their reference .txt files. All files will be aligned.
                        (default: None)
  --word-delimiter-reference WORD_DELIMITER_REFERENCE
                        The word delimiter token of the reference text.
                        (default: )
  --output-dir OUTPUT_DIR
                        The output dir containing all word segments (default:
                        aligned_segments)
  --show-plots-and-info
                        Use this flag to show all plots and alignment details
                        (default: False)
  --save-segments       Use this flag to save all word segments into
                        individual .wav files (default: False)
  ```

You can either provide i) a single pair using the --ref (reference) file and --wav (audio) file, or ii) an --align-folder containing multiple audio-reference pairs.

For instance, `python align.py --ref R_01_n5WzHj.txt --wav R_01_n5WzHj.wav` will output an `alignments_R_01_n5WzHj.txt` file starting with the following lines:

```csv
onset	offset	word
1.18	1.24	Na
1.34	1.64	isój
1.72	2.0	düņó
2.64	2.84	íma
3.06	3.36	türlǘ
3.5	3.78	türlǘ
3.92	4.42	hálove
6.0	6.08	Na
6.16	6.46	isój
```

The default model is a pre-trained one. To use your own, give the hugging face model using the `--model-name` flag. It can either be a remote hugging face model or a locally fine-tuned one.

If you want to change the folder in which the alignment files will be saved, provide the target folder using the `--output-dir` flag.

To save the word segments for easy inspection, use the `--save-segments` flag and the individual .wav segments (e.g., for the word `isój`) will be saved in the same folder.

If you need more information regarding the alignments, usually for debugging purposes, use the ` --show-plots-and-info` flag.

Note that if your audio files are long, it is likely that you will get a CUDA mem error for those files and you won't get an alignment. To align these files, use the `--no-cuda` option to run the script on the CPU. If you are aligning several pairs, the script will look for files that have no alignment file in the output folder, and will only run those on the CPU.

## Evaluate the ASR

You can use the following script to transcribe and evaluate a wav2vec model on a path containing audio files and their transcription.

```
python evaluate_asr.py -h

usage: evaluate_asr.py [-h] [--audio-path AUDIO_PATH] [--dataset-name DATASET_NAME] [--model MODEL] [--no-cuda] [--results-fname RESULTS_FNAME]

Script to evaluate audio files using a transformer model

optional arguments:
  -h, --help            show this help message and exit
  --audio-path AUDIO_PATH, -a AUDIO_PATH
                        Path to audio files and their transcription (default: None)
  --dataset-name DATASET_NAME
                        The file name of the .csv dataset containing the normalized reference text and the audio file path (default: None)
  --model MODEL, -m MODEL
                        Name of the transformer model (default: comodoro/wav2vec2-xls-r-300m-west-slavic-cv8)
  --no-cuda             Whether to use the CPU only (default: False)
  --results-fname RESULTS_FNAME
                        Name of csv file in which the evaluation results will be stored (default: results.csv)
```

You can either evaluate a folder containing .wav and .txt files, or provide a dataset .csv file. For instance: 

```
python evaluate_asr.py --audio-path /data/scratch/filotis/audio_segments/16000 --results-fname results_studio_test_set.csv
```

will generate a .csv file (`results_studio_test_set.csv`) in the following format:

```csv
"file_name","reference","transcription","wer","cer"
"/data/scratch/filotis/audio_segments/16000/R_09_NK9dIF_11.wav","i agá je janyštísal kóštono","i agá je janyštísal kóštono",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_10_n5WzHj_43.wav","agá ja ftásala u tæh čúknala vratána","agá ja ftásala u tæh čúknala vratána",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_05_n5WzHj_70.wav","póhnava annóš vratána","póhnava annóš vratána",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_09_NK9dIF_8.wav","dašlól je denǿn da právet svádbono i svírkyne gi je búlo ču faf cǽlo sélono","dašlól je denǿn da právet svádbono i svírkyne gi je búlo ču faf cǽlo sélono",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_54_NK9dIF_12.wav","at kak še vrítsi da izgášame","at kak še vrítsi da izgášame",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_36_n5WzHj_32.wav","faf sélono adín golǽm doš na móža da ti stóri kólkono zaráre še ti stóri faf kasabóno","faf sélono adín golǽm doš na móža da ti stóri kólkono zaráre še ti stóri faf kasabóno",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_73_NK9dIF_7.wav","pak žána at zengíne ni kotróni je ne paglǿva","pak žána at zengíne nikotróni je ne paglǿva",22.22,2.27
"/data/scratch/filotis/audio_segments/16000/R_32_n5WzHj_57.wav","razdelíli so vrítsi líryne i hasán si je atišlól pak na barčínono na kózyne","razdelíli so vrítsi líryne i hasán si je atišlól pak na barčínono na kózyne",0.0,0.0
"/data/scratch/filotis/audio_segments/16000/R_08_NK9dIF_56.wav","nevǽstana hi víka","nevǽstana hi víka",0.0,0.0
```