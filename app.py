from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
import pdfplumber
import tempfile
import os
import librosa

app = FastAPI()

# Allow frontend (dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models once (first run will download and may take time)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
transcriber = pipeline("automatic-speech-recognition", model="openai/whisper-base")

# ---------------- PDF endpoint ----------------
@app.post("/pdf")
async def summarize_pdf(file: UploadFile = File(...)):
    try:
        # read PDF from upload stream
        text = ""
        with pdfplumber.open(file.file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""

        if not text.strip():
            return {"error": "No readable text found in PDF."}

        # chunk text (if very long) and summarize
        max_chunk = 1000
        chunks = [text[i:i+max_chunk] for i in range(0, len(text), max_chunk)]
        summary_parts = []
        for chunk in chunks:
            out = summarizer(chunk, max_length=150, min_length=40, do_sample=False)
            summary_parts.append(out[0]["summary_text"])
        summary = " ".join(summary_parts).strip()
        return {"summary": summary}
    except Exception as e:
        return {"error": str(e)}

# ---------------- Audio endpoint ----------------
@app.post("/audio")
async def summarize_audio(file: UploadFile = File(...)):
    # save upload to temp file (librosa needs a file path)
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # load to numpy array with librosa (sampling rate 16k)
        speech, sr = librosa.load(tmp_path, sr=16000)
        # transcribe (pass numpy array)
        result = transcriber(speech, sampling_rate=16000)
        transcript = result.get("text", "").strip()

        if not transcript:
            return {"error": "No speech detected / transcription empty."}

        # summarize transcript
        max_chunk = 1000
        chunks = [transcript[i:i+max_chunk] for i in range(0, len(transcript), max_chunk)]
        summary_parts = []
        for chunk in chunks:
            out = summarizer(chunk, max_length=150, min_length=40, do_sample=False)
            summary_parts.append(out[0]["summary_text"])
        summary = " ".join(summary_parts).strip()

        return {"summary": summary, "transcript": transcript}
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
