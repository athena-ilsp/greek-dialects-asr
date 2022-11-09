`docker build -t pomak-api .`

`docker run --rm --name pomak-api-test -v $PWD/wav2vec2-pomak-model:/code/wav2vec2-pomak-model -p 18048:18048 pomak-api`
