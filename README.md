# Speech-to-text

Speech-to-text solutions for low-resourced languages using wav2vec 

# Steps to run the ASR pipeline

To be able to fine-tune your own model, make sure you [install all requirements](#how-to-install) and run the following steps:

### Data preparation

1. [Re-sample your audio files](#audio-sample-rate) to .wav 16kHz 16-bit mono (if needed)
2. [Normalize your transcription files](#normalize-transcription-files) (if needed)
   Furthermore, if your transcriptions are in .docx format, use [this helper script](helper_scripts/convert_docx_to_text.py) to convert them to .txt

### (Optional) audio segmentation

If your audio files are longer than 30" each, you need to obtain the speech-text alignments (i.e., onset and offset times for each word) to be able to segment the audio files into shorter ones. 

You can obtain the alignments via:
3. a. The [CTC-segmentation algorithm](#create-alignments) OR 
3. b. our [Universal SailAlign](https://gitlab.com/ilsp-spmd-all/filotis/universal_sail_align/-/tree/ipa_dict) script.

CTC-segmentation is less reliable if the pre-trained model used has not been exposed to the target language or if the audio files are long. we recommend using Universal SailAlign for the first iteration or for long audio files.

4. To segment the audio files based on the alignment files use our [wavsplitter](https://gitlab.com/ilsp-spmd-all/filotis/silent-pause-segmentation) (`silent-pause-segmentation') package.

### Dataset creation and fine-tuning

To fine-tune the model, you can either use the [Dockerfile (see the documentation here)](fine_tune/README.md) or run the following two scripts separately:

5. Use the [dataset creation script](#create-a-dataset) to create the training/evaluation/test splits
6. [Fine-tune](#fine-tune-a-model) a pre-trained model based on a related language (e.g., based on the language family)

## How to install

The package requires python >= 3.7. It is best if you install the packages within a virtual environment. For instance, if you're using conda:

```
# create a virtual environment named stt that uses Python version 3.9
conda create -y --name stt python=3.9

# activate the environment
conda activate stt
```

Some packages fail to install via conda. You can install part of them or all of them using pip:

`pip install -r requirements.txt`

If you want to deactivate the environment run: `conda deactivate`

*Note*: Depending on your CUDA version, you might need to install a different PyTorch version, otherwise you might end up with a version that only utilizes the CPU. For instance, for CUDA 11.4 install via:

`pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu114`

which results in the following torch* version:

```
torch==1.13.1
torchaudio==0.13.1
torchvision==0.14.1
```

To ensure you have properly installed torch:

```
>>> import torch
>>> torch.cuda.is_available()
True
```

### Submodule

Additionally, you need to install the submodule `asr_text_normalizer`:

```
# fetch the submodule
git submodule update --init --recursive

cd asr-text-preprocessing

pip install .
```

You should now be able to run all the following scripts.

## Audio sample rate

Before you start, make sure that your audio files are .wav *16kHz mono 16bit*. If you need to change the sample rate or the number of channels, use [this helper script](helper_scripts/README.md#convert-all-files-in-a-folder-to-16khz-mono)

## Create a dataset

Given a path that contains the audio files and the corresponding reference files in .txt format, you can easily create a .csv dataset using the following script:

`python fine_tune/create_dataset.py -h`

```
usage: Script to create a dataset in a csv format in order to use it with the dataloader when fine-tuning a model
      [-h] --corpus-dir CORPUS_DIR --dataset-name DATASET_NAME
      [--cutoff-duration CUTOFF_DURATION] [--no-split-dataset]
      [--training-decimal-fraction TRAINING_DECIMAL_FRACTION]
      [--eval-decimal-fraction EVAL_DECIMAL_FRACTION]
      [--test-decimal-fraction TEST_DECIMAL_FRACTION] [--seed SEED]
      [--encoding ENCODING] [--lang-code LANG_CODE] [--preprocess]
      [--no-lowercasing] [--exclude-files [EXCLUDE_FILES ...]]

options:
  -h, --help            show this help message and exit
  --corpus-dir CORPUS_DIR
                        A path to the corpus containing the audio files (*.wav) and the respective reference files (*.txt). E.g., /data/scratch/filotis/studio/ on asimov (default: None)
  --dataset-name DATASET_NAME
                        The csv name of the output dataset. Unless you have used --no-split-dataset, the dataset will be split and the prefixes 'test_', 'eval_' and 'training_' will be
                        added to the name. (default: None)
  --cutoff-duration CUTOFF_DURATION
                        Only include audio segments that have a total duration less than the threshold (in seconds). If you do not want that, give a really large threshold. (default:
                        25)
  --no-split-dataset    By default the dataset is split into training, eval, and test datasets. If you do NOT want to split the dataset, use the --no-split-dataset flag. Otherwise, the
                        dataset will be split and the corresponding prefix will be added to each split (e.g., test_dataset.csv). The default split fractions are 0.8-0.1-0.1 for
                        training, eval and test. Use the corresponding flags, e.g., --test-decimal-fraction, to change these. (default: True)
  --training-decimal-fraction TRAINING_DECIMAL_FRACTION
                        Decimal fraction of the training set. It is ignored if you use --no-split-dataset. (default: 0.8)
  --eval-decimal-fraction EVAL_DECIMAL_FRACTION
                        Decimal fraction of the evaluation set. It is ignored if you use --no-split-dataset. (default: 0.1)
  --test-decimal-fraction TEST_DECIMAL_FRACTION
                        Decimal fraction of the test set. It is ignored if you use --no-split-dataset. (default: 0.1)
  --seed SEED           This is used for reproducability together with the training fraction when splitting into training and test sets (default: 42)
  --encoding ENCODING   Text file encoding. (default: utf-8)
  --lang-code LANG_CODE
                        Language code; it is mainly needed for number/date conversion. (default: pk)
  --preprocess          Use this flag if the transcript is *not* normalized and needs to be processed. (default: False)
  --no-lowercasing      Use this flag to disable text lowercasing when pre-processing. The destination value is 'lowercase' which, by default, is set to True. (default: True)
  --exclude-files [EXCLUDE_FILES ...]
                        To exclude certain speakers or file ids from the dataset, give the corresponding speaker/file ids. For instance, --exclude-speakers 9G75fk will exclude all files
                        from speaker 9G75fk. --exclude-speakers 9G75fk R_01 will additionally exclude the audio file R_01 by any speaker (default: None)
```

For instance:

```python fine_tune/create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv```

will create a training set (`training_pomak_web_voice_collection.csv`) with 80% of the total audio segments, a test set (`test_pomak_web_voice_collection.csv`) with 10% of the segments, and an evaluation set (`eval_pomak_web_voice_collection.csv`) with the final 10% of the segments. To change the exact percentages use the `--training-decimal-fraction`, `--test-decimal-fraction`, and `--eval-decimal-fraction` arguments. They need to add up to 1.0 otherwise you will receive an error message stating the issue.

If you want one whole dataset instead of training/test/evaluation splits, use the `--no-split-dataset` option:

```python fine_tune/create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv --no-split-dataset```

This will output a single .csv file (pomak_web_voice_collection.csv) containing the pre-processed reference text and the physical path to the wav file.

All output dataset files are in the following format, where `path` is the absolute path and `sentence` the normalized reference text:

```csv
path,sentence
/data/scratch/filotis/audio_segments/16000/R_78_NK9dIF_35.wav,hóǧena víka
/data/scratch/filotis/audio_segments/16000/R_52_NK9dIF_13.wav,alá agýna némom níta annók fránka
/data/scratch/filotis/audio_segments/16000/R_08_n5WzHj_10.wav,žábana flíza faf bunáren
/data/scratch/filotis/audio_segments/16000/R_04_n5WzHj_46.wav,da jé zǿmiš da só ažónite
/data/scratch/filotis/audio_segments/16000/R_32_n5WzHj_45.wav,níta nǽko drúgo rábato da právi
/data/scratch/filotis/audio_segments/16000/R_25_xoVY9q_151.wav,i dal je rábato i dečǿmne mu
```

Optional steps:
1. If the reference text is not preprocessed, make sure you use the `--preprocess` flag, along with the language code (`--lang-code`) and, optionally, the file encoding if it's not utf-8 (`--encoding`).
2. Most likely the GPU memory will not be able to handle large audio segments when fine-tuning. There is a default duration cut-off threshold that checks the duration of the audio segments and only includes those that are beneath that threshold (in seconds). The default threshold is 25". To alter that threshold, use the `--cutoff-duration` flag. For instance, `--cutoff-duration 30` will exclude from the dataset audio segments that are longer than 30". If you don't want a threshold at all, provide a large number.

# Exclude certain speakers or audio files from the dataset

If you want to exclude a certain speaker or audio file pattern, provide a speaker id or a list of string after the `--exclude-files` flag.

For instance, `--exclude-files n5WzHj R_32` will exclude all files by speaker `n5WzHj` AND any files with the id `R_32`, even if they were read by another speaker.

# How to create a dataset in other languages:

As mentioned above, if your transcription files are not normalized, use the `--preprocess` option. Some pre-processing steps that have to do with number/date processing are Pomak-specific at the moment. To use with a new language, make sure:

- You provide a new language code, e.g., `el` for greek: `--lang-code el`
- You provide the correct transcription file encoding if it's not utf-8 (for instance in Pomak it's: `--encoding utf-8-sig`)

Additionally, you might need to edit the submodule script `asr-text-preprocessing/asr_text_normalizer/normalizer.py`:
1. If you are interested in date conversion, add your language code to the `MONTHS` dict (currently on L27)
2. If you are interested in number conversion, make sure your language code exists under the `asr-text-preprocessing/asr_text_normalizer/num2words` folder (e.g., `lang_EN.py` for English.). If it doesn't exist, you will need to create a new file and edit it according to the language rules. If the text normalizer script doesn't find the corresponding file, it will throw a warning letting you know that the numbers will *not* be converted.
3. If you want to simplify an alphabet (e.g., `ü -> u`, edit the `CHARS` dict)

Currently, all punctuation marks are being removed during processing.

## Fine-tune an XLS-R model

To adapt a wav2vec2 XLS-R model on your own data, use the above generated csv dataset file and the fine_tune/fine_tune_xlsr.py script:

`python fine_tune/fine_tune_xlsr.py -h`

```
usage: Script to fine-tune a wav2vec model [-h] [--pretrained-model PRETRAINED_MODEL] [--lang-family LANG_FAMILY]
                                            --output-model OUTPUT_MODEL [--word-delimiter-token WORD_DELIMITER_TOKEN] --training-dataset-name TRAINING_DATASET_NAME --eval-dataset-name EVAL_DATASET_NAME [--no-cuda] [--epochs EPOCHS]

optional arguments:
  -h, --help            show this help message and exit
  --pretrained-model PRETRAINED_MODEL
                        The hugging face wav2vec2 model that will be fine-tuned. If you don't know which one to choose, look for the language family or a related language here:
                        https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=downloads (default: None)
  --lang-family LANG_FAMILY
                        In case you don't know which pre-trained model to use and you cannot look it up on huggingface, provide the language family and a relevant model will be selected
                        for you.Currently supported options: ['slavic', 'latin', 'baltic', 'arabic', 'cyrillic'] (default: None)
  --output-model OUTPUT_MODEL
                        The name of the resulting fine-tuned model (default: None)
  --word-delimiter-token WORD_DELIMITER_TOKEN
                        The token separating words in the model. The default is a pipe instead of a space to make it more visible (default: |)
  --training-dataset-name TRAINING_DATASET_NAME
                        The file name of the .csv training dataset containing the normalized reference text and the audio file path. See: create_dataset.py (default: None)
  --eval-dataset-name EVAL_DATASET_NAME, --validation-dataset-name EVAL_DATASET_NAME
                        The file name of the .csv validation dataset containing the normalized reference text and the audio file path. See: create_dataset.py (default: None)
  --no-cuda             Whether to use the CPU only (default: False)
  --epochs EPOCHS       Number of training epochs (default: 35)
```

For instance:

`python fine_tune/fine_tune_xlsr.py --training-dataset-name training_pomak_web_voice_collection.csv --eval-dataset-name eval_pomak_web_voice_collection.csv --output-model wav2vec2-xlsr-west-slavic-pomak --lang-family slavic`

Will select the generic west-slavic model: `comodoro/wav2vec2-xls-r-300m-west-slavic-cv8`.

If you want to train a different model, use the `--pretrained-model` flag instead:

`python fine_tune/fine_tune_xlsr.py --pretrained-model classla/wav2vec2-large-slavic-parlaspeech-hr --training-dataset-name training_pomak_web_voice_collection.csv --eval-dataset-name eval_pomak_web_voice_collection.csv --output-model wav2vec2-parlaspeech-pomak`

The default word delimiter token is the pipe. If you want to change it to a blank space, use this flag: `---word-delimiter-token ' '`

In the unlikely case you want to train the model on a CPU-only, use the `--no-cuda` flag.

*Note*: If you do not set a specific CUDA number, it will look for the first one (CUDA 0). To specify a different one, make sure you assign a number using `CUDA_VISIBLE_DEVICES`:

`CUDA_VISIBLE_DEVICES=3 python fine_tune/fine_tune_xlsr.py --training-dataset-name training_pomak_web_voice_collection.csv --eval-dataset-name eval_pomak_web_voice_collection.csv --output-model wav2vec-pomak-web-demo --lang slavic`

## Align a .wav file to its reference text

This script takes as input an audio file and its normalized reference .txt file and outputs a tab-seperated file with the onset time (in seconds), offset (in seconds), and the aligned word.

*Note* that you need to provide normalized transcription files. You can use the following helper script to normalize them:

### Normalize transcription files

`python helper_scripts/normalize_transcription_dir.py -h`

```
usage: normalize_transcription_dir.py [-h] --txt-path TXT_PATH [--out-file OUT_FILE] [--encoding ENCODING] [--lang LANG]
                                      [--nj NJ] [--lowercase] [--remove-accents] [--remove-punctuation]
                                      [--lexicalize-dates-and-numbers]

Script to preprocess a text for ASR training and testing

optional arguments:
  -h, --help            show this help message and exit
  --txt-path TXT_PATH, --text TXT_PATH, -t TXT_PATH
                        Path to text folder (default: None)
  --out-file OUT_FILE   Path to output text file (default: None)
  --encoding ENCODING   Text file encoding. Use utf-8-sig for pomak,
                        or utf-8 for most other languages (default: utf-8)
  --lang LANG           Language code; it is mainly needed for number/date
                        conversion during normalization, or for the SpaCy
                        model during tokenization. For instance, use 'pk'
                        for Pomak or 'el' for Greek. If left empty, the dates
                        and numbers will not be converted. (default: None)
  --nj NJ               Number of jobs to use. Single thread by default (default: 1)
  --lowercase, --no-lowercase
                        Convert to lowercase (default: True)
  --remove-accents, --no-remove-accents
                        Remove accents from characters (default: False)
  --remove-punctuation, --no-remove-punctuation
                        Remove punctuation from sentences (default: True)
  --lexicalize-dates-and-numbers, --no-lexicalize-dates-and-numbers
                        Convert dates and numbers to lexical representations (default: True)
```

For instance, to normalize the Pomak files in place:

`python helper_scripts/normalize_transcription_dir.py --txt studio_xanthis_16kHz/ref/ --lang pk --nj 40`

If you want to save them in a different folder, use the `--out-file` option.

When you have normalized files, you can obtain the alignments:

### Create alignments

`python create_alignments.py -h`

```
usage: create_alignments.py [-h] [--model-name MODEL_NAME] [--lang-family LANG_FAMILY]
                            [--no-cuda] [--wav WAV] [--ref REF] [--audio-folder AUDIO_FOLDER]
                            [--transcription-folder TRANSCRIPTION_FOLDER]
                            [--word-delimiter-reference WORD_DELIMITER_REFERENCE]
                            [--delimiter DELIMITER] [--output-dir OUTPUT_DIR]
                            [--show-plots-and-info] [--save-word-segments]

Align a reference file and a corresponding wav file

optional arguments:
  -h, --help            show this help message and exit
  --model-name MODEL_NAME
                        A hugging face pre-trained model (local or remote). If you don't know which one to choose, look for the language family or a related language here:
                        https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=downloads (default: None)
  --lang-family LANG_FAMILY
                        In case you don't know which pre-trained model to use and you cannot look it up on huggingface, provide the language family and a relevant model will be selected
                        for you.Currently supported options: ['slavic', 'latin', 'baltic', 'arabic', 'cyrillic'] (default: None)
  --no-cuda             Use this flag to run on CPUs only, even if a GPU is available (default: False)
  --wav WAV             the audio file that will be aligned (default: None)
  --ref REF             The *normalized* reference txt file with the transcription. If you need to normalize the files, refer to: python asr-text-
                        preprocessing/asr_text_normalizer/normalizer.py -h (default: None)
  --audio-folder AUDIO_FOLDER
                        Path to a folder containing multiple .wav files (default: None)
  --transcription-folder TRANSCRIPTION_FOLDER
                        Path to a folder containing the *normalized* reference .txt files of the audio files above. You can leave it empty if the .txt files are in the same folder as
                        the audio files. (default: None)
  --word-delimiter-reference WORD_DELIMITER_REFERENCE
                        The word delimiter token of the reference text. Usually it's just a blank space. (default: )
  --delimiter DELIMITER
                        Output file delimiter (between onset, offset, and word) (default: )
  --output-dir OUTPUT_DIR
                        The output dir containing all word segments (default: alignment_files)
  --show-plots-and-info
                        Use this flag to show all plots and alignment details (default: False)
  --save-word-segments  Use this flag to save all word segments into individual .wav files (default: False)
  ```

You can either provide i) a single pair using the --ref (reference) file and --wav (audio) file, or ii) an --audio-folder and --transcription-folder containing multiple audio-reference pairs.

For instance, `python create_alignments.py --ref examples/R_274_n5WzHj.txt --wav examples/R_274_n5WzHj.wav --lang-family slavic --output-dir alignments` will output an `alignments/alignments_R_274_n5WzHj.lab` file starting with the following lines:

```csv
onset	offset	word
1.522	2.283	zatvóreny
2.443	2.543	še
2.643	2.763	so
3.023	3.384	útre
3.984	4.265	vrit
4.365	5.286	mečítevene
5.626	5.846	faf
5.947	6.527	górnese
6.808	7.388	pomácky
```

If you want to change the folder in which the alignment files will be saved, provide the target folder using the `--output-dir` flag.

As mentioned in the help message above, there is no default model. You need to provide a hugging face pre-trained model (local or remote). If you don't have a model and you don't know which one to choose, look for the language family or a related language [here](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&sort=downloads) and provide the model name using the `--model-name` flag.

If you cannot chose a model from the Hugging Face space, use the `--lang-family` and a generic model for that language family will be selected for you. For instance, for Pomak you can use `--lang-family slavic`. In cases where such generic model doesn't exist, we automatically use a pre-trained multilingual model ([`voidful/wav2vec2-xlsr-multilingual-56`](https://huggingface.co/voidful/wav2vec2-xlsr-multilingual-56)).

Note that:
1. the pre-trained model relevance is crucial for the alignment process. For instance, if you use the multilingual model (`--model voidful/wav2vec2-xlsr-multilingual-56`) for the Pomak example file, you will receive incorrect onset and offset times. For easy inspection of the alignment quality, you can save the word segments using the `--save-segments` flag. The individual .wav segments (e.g., the word `zatvóreny`) will be saved in the same folder. If you need more information regarding the alignments, usually for debugging purposes, use the ` --show-plots-and-info` flag.
2. if your audio files are long, it is likely that you will get a CUDA mem error for those files and you won't get an alignment. To align these files, use the `--no-cuda` option to run the script on the CPU. If you are aligning several pairs, the script will look for files that have no alignment file in the output folder, and will only run those on the CPU.

## Evaluate the ASR

You can use the following script to transcribe and evaluate a wav2vec model on a path containing audio files and their transcription.

`python evaluate_asr.py -h`

```
usage: evaluate_asr.py [-h] [--audio-path AUDIO_PATH]
                       [--dataset-name DATASET_NAME] [--model-name MODEL_NAME]
                       [--checkpoint-id CHECKPOINT_ID] [--no-cuda]
                       [--results-fname RESULTS_FNAME] [--preprocess]
                       [--encoding TXT_ENCODING] [--lang-code LANG_CODE]

Script to evaluate audio files using a transformer model

optional arguments:
  -h, --help            show this help message and exit
  --audio-path AUDIO_PATH, -a AUDIO_PATH
                        Path to audio files and their transcription. Use this
                        option if you have a folder you want to evaluate, or
                        the `--dataset-name` flag if you have generated a
                        dataset (e.g., using create_dataset.py). (default:
                        None)
  --dataset-name DATASET_NAME
                        The file name of the .csv dataset containing the
                        normalized reference text and the audio file path
                        (default: None)
  --model-name MODEL_NAME, -m MODEL_NAME
                        A hugging face pre-trained model (local or remote).
                        If you don't know whichone to choose, look for the
                        language family or a related language here:
                        https://huggingface.co/models?pipeline_tag=automatic-
                        speech-recognition&sort=downloads (default: None)
  --checkpoint-id CHECKPOINT_ID
                        In case you use a local model and there are several
                        model checkpoints, you can specify which one to use.
                        If left empty, the latest checkpoint will be used.
                        (default: None)
  --no-cuda             Use this flag if you want to evaluate on CPU only
                        (default: False)
  --results-fname RESULTS_FNAME
                        Name of csv file in which the evaluation results will
                        be stored (default: results.csv)
  --preprocess          Use this flag if the transcript is *not* normalized
                        and needs to be processed. (default: False)
  --encoding ENCODING   (It is only used when paired with --audio-path. The
                        other option, --dataset-name, contains normalized
                        texts). Reference text encoding. (default: utf-8)
  --lang-code LANG_CODE
                        (It is only used when paired with --audio-path and
                        --preprocess. The other option, --dataset-name,
                        contains normalized texts).The (two-letter) language
                        code (e.g., 'pk' for Pomak) is only important for
                        num2words, i.e., for the conversion of numbers into
                        words, which is a language-specific text
                        normalization step. For more details see
                        https://gitlab.com/ilsp-spmd-all/speech/asr-text-
                        preprocessing (default: None)
```

You can either evaluate a folder containing .wav and .txt files, or provide a dataset .csv file. For instance: 

`
python evaluate_asr.py --audio-path /data/scratch/filotis/audio_segments/16000 --results-fname results_studio_test_set.csv --model-name classla/wav2vec2-large-slavic-parlaspeech-hr
`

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

It is best, however, to use the dataset split that you created via `fine_tune/create_dataset.py` to fine-tune the model. In that case, run:

`
python evaluate_asr.py --dataset-name test_dataset.csv --results-fname results_studio_test_set.csv --model-name classla/wav2vec2-large-slavic-parlaspeech-hr
`

## ASR wav file inference

For inference, refer to [this README](api/README.md) in the `api` folder.
