# How to run the dockerized Speech-to-Text API 

First, you need to build a Docker image. For better handling, give it a name, for instance `pomak-api`. To build the image, run:

`docker build -t pomak-api .`

To run the container, you need to use the built image and mount the pretrained wav2vec2 speech-to-text model using the `-v` flag. Note that you need to give an absolute path. For instance, if your model is in the current directory under the folder `wav2vec2-pomak-model`, run:

`docker run --rm --name pomak-api-test -v $PWD/wav2vec2-pomak-model:/code/wav2vec2-pomak-model -p 18048:18048 pomak-api`

To run the docker container in the background, use the `--detach` flag:

`docker run --detach --rm --name pomak-api-test -v $PWD/wav2vec2-pomak-model:/code/wav2vec2-pomak-model -p 18048:18048 pomak-api`
