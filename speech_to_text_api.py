import io

import librosa
from fastapi import FastAPI, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from speech_to_text import SpeechToText

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

model_name = "comodoro/wav2vec2-xls-r-300m-west-slavic-cv8"
use_cuda = True

asr_service = SpeechToText(model_name=model_name, use_cuda=use_cuda)


@app.post("/files/")
async def create_file(file: bytes = File()):
    librosa.load(file)
    return {"file_size": len(file)}


@app.post("/transcribe/")
async def create_upload_file(wav: bytes = File(), align: bool = Form()):
    """upload a file and transcribe it"""
    # wav_contents = await wav.read()
    print(len(wav))
    print(type(wav))
    speech_array, _ = librosa.load(io.BytesIO(wav), sr=16000)
    asr_results = asr_service.transcribe(
        speech_array=speech_array, include_time_offsets=align
    )
    if align:
        return {"text": asr_results[0], "alignments": asr_results[1]}
    return {"text": asr_results, "alignments": {}}


# give wav file bytes and align=True or False
def transcribe(speech_array, include_time_offsets):
    """transcribe a file"""
    transcriptions = asr_service.transcribe(
        speech_array, include_time_offsets=include_time_offsets
    )
    return transcriptions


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
