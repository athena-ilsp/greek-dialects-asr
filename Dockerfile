FROM python:3.8

RUN apt-get update -y && \
    apt-get install -y libsndfile1-dev

WORKDIR /code
 
COPY ./requirements-api.txt /code/requirements.txt

# install the requirements
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# copy the python script 
COPY ./speech_to_text_api.py /code/speech_to_text_api.py
COPY ./speech_to_text.py /code/speech_to_text.py
# copy the template css files
COPY ./static /code/static
# copy the model
COPY ./wav2vec2-pomak-12h-studio/ /code/wav2vec2-pomak-model

# run the app
CMD ["uvicorn", "speech_to_text_api:app", "--host", "0.0.0.0", "--port", "18048"]
