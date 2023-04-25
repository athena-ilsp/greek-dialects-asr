FROM python:3.9

WORKDIR /code

RUN apt-get update -y && \
    apt-get install -y libsndfile1-dev ffmpeg

COPY requirements.txt .
COPY whisper_api.py .
# copy the template css files
COPY ./static /code/static

RUN pip3 install --no-cache-dir --upgrade -r requirements.txt

# Set here the Whisper model name (e.g., base, large, large-v2)
ARG MODEL_NAME
ENV MODEL_NAME=$MODEL_NAME

# run the app
CMD ["uvicorn", "whisper_api:app", "--host", "0.0.0.0", "--port", "18048"]