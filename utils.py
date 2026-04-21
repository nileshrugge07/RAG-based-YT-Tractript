from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs
import yt_dlp
from faster_whisper import WhisperModel
import os


# -----------------------------
# Extract Video ID
# -----------------------------
def extract_video_id(url):
    parsed = urlparse(url)

    if parsed.hostname == "youtu.be":
        return parsed.path[1:]

    if parsed.hostname in ("youtube.com", "www.youtube.com"):
        return parse_qs(parsed.query).get("v", [None])[0]

    return None


# -----------------------------
# METHOD 1: YouTube Transcript API
# -----------------------------
def get_youtube_transcript(video_id):
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id)

    data = []
    for t in transcript:
        data.append({
            "text": t.text,
            "start": int(t.start)
        })

    return data


# -----------------------------
# METHOD 2: Download LIMITED audio (FIXED)
# -----------------------------
def download_audio(url):
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": "audio.%(ext)s",
        "quiet": True,

        # 🔥 ONLY FIRST 60 SECONDS (SAFE FOR LOW RAM)
        "postprocessor_args": [
            "-ss", "0",
            "-t", "60"
        ]
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return "audio.webm"

# -----------------------------
# METHOD 2: Whisper (Memory Safe)
# -----------------------------
def transcribe_audio(file_path):

    # 🔥 LIGHTWEIGHT MODEL
    model = WhisperModel(
        "tiny",
        compute_type="int8"   # low memory usage
    )

    segments, _ = model.transcribe(file_path)

    data = []
    for seg in segments:
        data.append({
            "text": seg.text,
            "start": int(seg.start)
        })

    return data


# -----------------------------
# MAIN FUNCTION (HYBRID)
# -----------------------------
def get_transcript(url):
    video_id = extract_video_id(url)

    if not video_id:
        raise ValueError("Invalid YouTube URL")

    # 🔥 TRY FAST METHOD FIRST
    try:
        print("✅ Trying YouTube Transcript API...")
        data = get_youtube_transcript(video_id)
        return data

    except Exception as e:
        print("⚠️ Transcript API failed:", e)

    # 🔥 FALLBACK TO WHISPER
    try:
        print("🔄 Switching to Whisper (fallback)...")

        audio_file = download_audio(url)
        data = transcribe_audio(audio_file)

        # cleanup
        if os.path.exists(audio_file):
            os.remove(audio_file)

        return data

    except Exception as e:
        raise Exception(
            "❌ Both methods failed.\n\n"
            "👉 Try:\n"
            "- Different video\n"
            "- Shorter video\n"
            "- Restart app\n\n"
            f"Error: {str(e)}"
        )