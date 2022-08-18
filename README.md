# Speech-to-text

Speech-to-text solutions for low-resourced languages using wav2vec 

## Create a dataset

Given a path that contains the audio files (.wav or .mp3) and the corresponding reference files in .txt format, you can easily create a .csv dataset using the following script:

```python create_dataset.py -h```

```
usage: Script to create a dataset in a csv format in order to use it with the dataloader when fine-tuning a model
       [-h] --corpus-dir CORPUS_DIR [--dataset-name DATASET_NAME]

optional arguments:
  -h, --help            show this help message and exit
  --corpus-dir CORPUS_DIR
                        A path to the corpus containing the audio files (*.wav) and the respective reference files (*.txt). E.g., /data/scratch/filotis/studio/ on asimov
  --dataset-name DATASET_NAME
                        The csv name of the output dataset
```

For instance:

```python create_dataset.py --corpus-dir /data/scratch/filotis/web_voice_collection/ --dataset-name pomak_web_voice_collection.csv```

will output a csv file (pomak_web_voice_collection.csv) containing the pre-processed reference text and the physical path to the wav file.
