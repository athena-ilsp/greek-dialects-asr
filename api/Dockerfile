FROM python:3.9

RUN apt-get update -y && \
    apt-get install -y libsndfile1-dev
# add ffmpeg as well in case of file conversion
RUN apt-get install -y ffmpeg

WORKDIR /code
 
COPY ./requirements.txt /code/requirements.txt

# install the requirements
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# copy the python script 
COPY ./speech_to_text_api.py /code/speech_to_text_api.py
COPY ./speech_to_text.py /code/speech_to_text.py
# copy the template css files
COPY ./static /code/static

# run the app
CMD ["uvicorn", "speech_to_text_api:app", "--host", "0.0.0.0", "--port", "18048"]
