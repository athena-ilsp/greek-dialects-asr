import io

import librosa
from fastapi import FastAPI, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional, Union

from speech_to_text import SpeechToText

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

model_name = "wav2vec2-pomak-model"
use_cuda = False

asr_service = SpeechToText(model_name=model_name, use_cuda=use_cuda)


@app.post("/transcribe/")
async def create_upload_file(wav: bytes = File(), align: Union[bool, None] = Form(default=False)):
    """upload a file and transcribe it"""
    print(align)
    if not align:
        align = False
    speech_array, _ = librosa.load(io.BytesIO(wav), sr=16000)
    asr_results = asr_service.transcribe(
        speech_array=speech_array, include_time_offsets=align
    )
    # if there is a GPU-related error, return it here
    if asr_results[0] == None:
        return {"text": None, "alignments": {}, "error": asr_results[1]}

    if align:
        return {"text": asr_results[0], "alignments": asr_results[1], "error": None}
    return {"text": asr_results, "alignments": {}, "error": None}


@app.get("/", response_class=HTMLResponse)
async def main():
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <title>Transcribe a .wav file</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
    <!--===============================================================================================-->
        <link rel="stylesheet" type="text/css" href="static/css/bootstrap.min.css">
    <!--===============================================================================================-->
        <link rel="stylesheet" type="text/css" href="/static/css/util.css">
        <link rel="stylesheet" type="text/css" href="/static/css/main.css">
        <link rel="stylesheet" type="text/css" href="/static/css/main.css">
    <!--===============================================================================================-->
    </head>
    <body>
        <div class="limiter">
            <div class="container-login100">
                <div class="wrap-login100">
                    <form class="login100-form validate-form" action="/transcribe/" enctype="multipart/form-data" method="post">
                        <span class="login100-form-title p-b-26">
                            Transcribe a .wav file
                        </span>
                        <div class="wrap-input100">
                            <input name="wav" type="file">
                        </div>
                        <div class="wrap-input100">
                            <input type="checkbox" id="align" name="align" checked>
                            <label for="align">Include word alignments</label>
                        </div>

                        <div class="container-login100-form-btn">
                            <div class="wrap-login100-form-btn">
                                <div class="login100-form-bgbtn"></div>
                                <button class="login100-form-btn">
                                    Submit
                                </button>
                            </div>
                        </div>
                    </form>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=content)
