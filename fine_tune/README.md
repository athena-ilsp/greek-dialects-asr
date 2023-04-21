# Dockerized ASR (wav2vec2-XLS-R) training

## Build the Docker image

First, you need to build a Docker image. For better handling, give it a name, for instance `xlsr-training`. To build the image, run:

`docker build -t xlsr-training --build-arg pretrained_model=voidful/wav2vec2-xlsr-multilingual-56 .`

If you want to give more arguments instead of using the default ones, provide more `--build-arg`:

`docker build -t xlsr-training --build-arg pretrained_model=voidful/wav2vec2-xlsr-multilingual-56 --build-arg epochs=10 --build-arg CUDA_VISIBLE_DEVICES=1 .`

### Available arguments

The options are the same as the ones used for each script. 

For dataset creation (see the script documentation [here](../README.md#create-a-dataset))

```
lang_code (default: None)
preprocess (default: False)
encoding (default: utf-8)
no_lowercasing (default: True)
exclude_files (default: None)
```

Whereas for fine-tuning (see the script documentation [here](../README.md#fine-tune-an-xls-r-model)):

```
pretrained_model (default: None)
lang_family (default: None)
epochs(default: 35)
output_model (default: wav2vec2-output-model)
learning_rate (default: 3e-4)
keep_lm (default: False)
```

## Run the container

To run the container, you need to use the built image and:

- mount the output model folder and the audio and reference folders using the `-v` flag. Note that you need to give an absolute path. For instance, if your files are in the current directory under the folder `corpus`, run:

`docker run --rm --name pomak-training -v $PWD/corpus:/fine_tune/corpus -v $PWD/output_model:/fine_tune/output_model xlsr-training`

**Make sure to provide short audio files (< 30" each) together with their reference .txt files.**

If you get errors and you want to use the container interactively:

`docker run -it --name pomak-training -v $PWD/corpus:/fine_tune/corpus -v $PWD/output_model:/fine_tune/output_model xlsr-training /bin/bash`

To run the docker container in the background, use the `--detach` flag:

`docker run --detach --rm --name pomak-training -v $PWD/corpus:/fine_tune/corpus xlsr-training`
