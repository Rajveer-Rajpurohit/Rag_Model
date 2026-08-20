import os
from io import BytesIO

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from services.sarvam_stt import transcribe_audio


load_dotenv()


app = FastAPI()


# Allow your frontend to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():

    return {
        "status": "ok"
    }


@app.post("/voice")
async def voice_to_text(audio: UploadFile = File(...)):

    audio_bytes = await audio.read()

    audio_file = BytesIO(audio_bytes)
    audio_file.name = audio.filename

    result = transcribe_audio(audio_file)

    return result