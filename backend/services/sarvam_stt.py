import os

from dotenv import load_dotenv
from sarvamai import SarvamAI


load_dotenv()


client = SarvamAI(
    api_subscription_key=os.getenv("SARVAM_API_KEY")
)


def transcribe_audio(audio_file):

    response = client.speech_to_text.transcribe(
        file=audio_file,
        model="saaras:v3",
        mode="transcribe"
    )

    return {
        "transcript": response.transcript,
        "language_code": response.language_code
    }