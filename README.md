# Speech-to-text

Speech-to-text solutions for low-resourced languages using wav2vec 

## Create a dataset

Given a path that contains the audio files (.wav or .mp3) and the corresponding reference files in .txt format, you can easily create a .csv dataset using the following script:

```python create_dataset.py -h```

```
usage: Script to create a dataset in a csv format in order to use it with the dataloader when fine-tuning a model [-h] 
--corpus-dir CORPUS_DIR
[--dataset-name DATASET_NAME]
[--split-training-fraction SPLIT_TRAINING_FRACTION]
[--seed SEED]

optional arguments:
  -h, --help            show this help message and exit
  --corpus-dir CORPUS_DIR
                        A path to the corpus containing the audio files (*.wav) and the respective reference files (*.txt). E.g., /data/scratch/filotis/studio/ on asimov
                        (default: None)
  --dataset-name DATASET_NAME
                        The csv name of the output dataset. If used together with --split-training-fraction, the prefix 'test' and 'training' will be added to the name.
                        (default: pomak_dataset.csv)
  --split-training-fraction SPLIT_TRAINING_FRACTION
                        To split the dataset into training and test datasets, choose a fraction for the training set split. If you don't want to split the dataset at all,
                        leave the default '1.0' for the training fraction. (default: 1.0)
  --seed SEED           This is used for reproducability together with the training fraction when splitting into training and test sets (default: 42)
```

For instance:

```python create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv```

will output a csv file (pomak_web_voice_collection.csv) containing the pre-processed reference text and the physical path to the wav file.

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


## Align a single .wav file to its reference text


```
python align.py -h

usage: Align a reference file and a corresponding wav file [-h] [--model_name MODEL_NAME] [--seed SEED] [--cuda] [--sample_rate SAMPLE_RATE] [--wav WAV] [--ref REF]

optional arguments:
  -h, --help            show this help message and exit
  --model_name MODEL_NAME
                        A hugging face pre-trained model. Alternative model: classla/wav2vec2-xls-r-parlaspeech-hr
  --seed SEED           A seed for torch randomizer
  --cuda                Use the GPU when available
  --sample_rate SAMPLE_RATE, -sr SAMPLE_RATE
                        The wav audio file sample rate
  --wav WAV             the audio file that will be aligned
  --ref REF             The reference txt file with the transcription
  ```

## Evaluate an ASR

You can use the following script to transcribe and evaluate a wav2vec model on a path containing audio files and their transcription.

```
python evaluate_asr.py -h

usage: evaluate_asr.py [-h] --audio_path AUDIO_PATH [--model MODEL] [--cuda] [--results_fname RESULTS_FNAME]

Script to evaluate audio files using a transformer model

optional arguments:
  -h, --help            show this help message and exit
  --audio-path AUDIO_PATH, -a AUDIO_PATH
                        Path to audio files and their transcription (default: None)
  --model MODEL, -m MODEL
                        Name of the transformer model (default: comodoro/wav2vec2-xls-r-300m-west-slavic-cv8)
  --cuda                Whether to use the GPU (default: False)
  --results-fname RESULTS_FNAME
                        Name of csv file in which the evaluation results will be stored (default: results.csv)
```

For instance: 

```
python evaluate_asr.py --audio-path /data/scratch/filotis/web_voice_collection/ --results-fname wav2vec_xlsr_web_recordings.csv --cuda
```

will generate a .csv file (`wav2vec_xlsr_web_recordings.csv`) in the following format:

```csv

```