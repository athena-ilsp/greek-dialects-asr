FROM nvidia/cuda:11.4.0-base-ubuntu20.04

# Set environment variable for CUDA_HOME
ENV CUDA_HOME /usr/local/cuda

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# Update package repositories
RUN apt-get update && apt-get install -y --no-install-recommends apt-utils

# Install dependencies
RUN apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libsndfile1-dev \
    ffmpeg \
    sox \
    git \
    python3-pip && \
    rm -rf /var/lib/apt/lists

WORKDIR /whisper

COPY convert_to_16kHz_mono.sh /whisper/convert_to_16kHz_mono.sh

# Install PyTorch with CUDA 11.4 support
RUN pip install torch torchvision torchaudio -f https://download.pytorch.org/whl/cu114/torch_stable.html
# Install whisper and numpy version 1.23.5 (otherwise it throws a numba issue)
RUN pip install git+https://github.com/openai/whisper.git numpy==1.23.5

# Set environment variables for CUDA
ENV LD_LIBRARY_PATH /usr/local/cuda/lib64:${LD_LIBRARY_PATH}
ENV PATH="/usr/local/cuda/bin:${PATH}"

# If not set, it detects the language on its own 
ARG LANGUAGE
ENV LANGUAGE=$LANGUAGE

# Prepend "--language " to the language value if it's not empty
RUN if [ ! -z "$LANGUAGE" ]; then \
      export LANGUAGE="--language $LANGUAGE"; \
    fi

# Set "base" as the default model. Other options:
# tiny,base,small,medium,large-v1,large-v2,large
ARG MODEL="base"
ENV MODEL=$MODEL

# create the output directory if it doesn't exist already
CMD mkdir -p results

# convert the audio files to 16kHz mono and transcribe
CMD bash convert_to_16kHz_mono.sh audio; whisper --output_dir results --model $MODEL $LANGUAGE audio/*.wav
