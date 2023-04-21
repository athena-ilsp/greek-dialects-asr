#FROM nvidia/cuda:11.4.0-base-ubuntu20.04
FROM nvidia/cuda:11.5.1-base-ubuntu20.04

# Set environment variable for CUDA_HOME
ENV CUDA_HOME /usr/local/cuda

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# Update packages and install dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    git \
    git-lfs \
    curl \
    ca-certificates \
    libsndfile1-dev \
    ffmpeg \
    cuda-toolkit-11-4 \
    python3.9 \
    python3.9-dev \
    python3.9-distutils \
    libpython3-dev \
    libpython3.9-dev \
    gcc \
    g++ && \
    rm -rf /var/lib/apt/lists

# Install pip for Python 3.9
RUN curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3.9 get-pip.py && \
    rm get-pip.py

WORKDIR /fine_tune

# copy all relevant files
COPY *.py ./
COPY requirements.txt ./

# install the requirements
RUN pip3.9 install -r requirements.txt

# Install the text preprocessing submodule
RUN git clone https://gitlab.com/ilsp-spmd-all/filotis/asr-text-preprocessing.git
WORKDIR asr-text-preprocessing
RUN pip3.9 install .

# Upgrade otherwise you will get: urllib3 (1.26.15) or chardet (3.0.4) doesn't match a supported version
RUN pip3.9 install --upgrade requests

# Set environment variables for CUDA
ENV LD_LIBRARY_PATH ${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV PATH="/usr/local/cuda/bin:${PATH}"

# Set CUDA device as the default device
ARG CUDA_VISIBLE_DEVICES=0
ENV CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES

WORKDIR /fine_tune

# Define the arguments for the dataset creation script
ARG lang_code=None
ARG preprocess=False
ARG encoding=utf-8
ARG no_lowercasing=True
ARG exclude_files=False

# Pass the arguments to the Python script using environment variables
ENV LANG_CODE=$lang_code
ENV PREPROCESS=${preprocess}
ENV ENCODING=${encoding}
ENV NO_LOWERCASING=${no_lowercasing}
ENV EXCLUDE=${exclude_files}

# Define the arguments for the fine-tuning script
ARG pretrained_model=None
ARG lang_family=None
ARG epochs=35
ARG output_model=wav2vec2-output-model
ARG learning_rate=3e-4
ARG keep_lm=False

# Pass the arguments using env variables
ENV PRETRAINED_MODEL=${pretrained_model}
ENV LANG_FAMILY=${lang_family}
ENV EPOCHS=${epochs}
ENV OUTPUT_MODEL=${output_model}
ENV LRATE=${learning_rate}
ENV KEEP_LM=${keep_lm}

# create the dataset and fine-tune the model
CMD python3.9 create_dataset.py --corpus-dir corpus --dataset-name dataset.csv --lang-code=$LANG_CODE \
    --preprocess=$PREPROCESS --encoding=$ENCODING --no-lowercasing=$NO_LOWERCASING --exclude-files=$EXCLUDE; \
    python3.9 fine_tune_xlsr.py --pretrained-model=$PRETRAINED_MODEL --lang-family=$LANG_FAMILY \
    --output-model=output_model/$OUTPUT_MODEL --training-dataset training_dataset.csv \
    --eval-dataset eval_dataset.csv --epochs=$EPOCHS --learning-rate=$LRATE --keep-lm=$KEEP_LM
