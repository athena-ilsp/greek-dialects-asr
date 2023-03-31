FROM nvidia/cuda:10.2-cudnn7-devel-ubuntu18.04

RUN apt update && \
    apt install -y bash \
                   build-essential \
                   git \
                   curl \
                   ca-certificates \
                   libsndfile1-dev \
                   ffmpeg \
                   python3 \
                   python3-pip && \
    rm -rf /var/lib/apt/lists

#RUN apt-get update -y && \
#    apt-get install -y libsndfile1-dev ffmpeg


RUN python3 -m pip install --no-cache-dir --upgrade pip

WORKDIR /fine_tune

# copy all relevant files
COPY *.py ./
COPY helper_scripts ./
COPY requirements.txt ./

# install the requirements
RUN pip install -r requirements.txt --global-option="--cpp_ext" --global-option="--cuda_ext" 

# create the dataset
CMD ["python", "create_dataset.py", "--corpus-dir", "corpus", "--dataset-name", "dataset.csv"]

# fine-tune the model
CMD ["python", "fine_tune_xlsr.py", "--lang-family", "slavic", "--output-model", "wav2vec-test", "--training-dataset", "training_dataset.csv", "--eval-dataset", "eval_dataset.csv", "--epochs", "35"]
