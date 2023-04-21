# Speech-to-text using Whisper

## How to run the dockerized Speech-to-Text API

First, you need to build a Docker image. For better handling, give it a name, for instance `whisper-api`. To build the image, run:

`docker build -t whisper-api .`

The default Whisper model is `base`. To use a different one, e.g., `large-v2`:

`docker build -t whisper-api --build-arg MODEL_NAME=large-v2 .`

To run the container, you need to use the built image:

`docker run -p 18048:18048 whisper-api`

To change the port to, e.g., 12345:

`docker run -p 12345:18048 whisper-api`

# How to transcribe

You can either transcribe one file at a time via the terminal:

`curl -F "audio=@/path/to/file" http://0.0.0.0:18048/transcribe`

or use the web-based interface: `http://0.0.0.0:18048`

# Google colab

We have also added a [Google colab notebook](https://colab.research.google.com/drive/1U8ThW6JEOpe_3J7HqVgr-sjxPaZcpB2R?usp=sharing) that allows you to transcribe a single .wav file or a .zip containing one or several audio files.
