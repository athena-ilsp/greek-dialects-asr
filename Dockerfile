FROM python:3.8

WORKDIR /code
 
COPY ./requirements-api.txt /code/requirements.txt

# install the requirements
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# copy the python script 
COPY ./speech_to_text_api.py /code/speech_to_text_api.py

EXPOSE 18048
# run the app
CMD ["uvicorn", "speech_to_text_api:app", "--host", "0.0.0.0", "--port", "18048"]
