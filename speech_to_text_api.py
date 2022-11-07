import librosa
from fastapi import FastAPI, File, Form, UploadFile

from speech_to_text import SpeechToText

app = FastAPI()

model_name = "comodoro/wav2vec2-xls-r-300m-west-slavic-cv8"
use_cuda = True

asr_service = SpeechToText(model_name=model_name, use_cuda=use_cuda)


@app.post("/files/")
async def create_file(file: bytes = File()):
    librosa.load(file)
    return {"file_size": len(file)}


@app.post("/transcribe/")
async def create_upload_file(
    wav: UploadFile, sample_rate: int = Form(), align: bool = Form()
):
    """upload a file and transcribe it"""
    wav_contents = await wav.read()
    speech_array, _ = librosa.load(wav_contents, sr=sample_rate)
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
