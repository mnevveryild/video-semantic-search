"""Video -> transcript.json hattı."""
import json
from pathlib import Path

from vss.asr.whisper import WhisperTranscriber
from vss.audio.extract import extract_audio
from vss.audio.segmenting import merge_segments
from vss.audio.vad import detect_speech
from vss.audio.wav import SAMPLE_RATE, load_wav

MAX_CHUNK_S = 25.0


def transcribe_video(
    video_path: Path,
    transcriber: WhisperTranscriber,
    audio_dir: Path = Path("data/audio"),
    transcript_dir: Path = Path("data/transcripts"),
) -> Path:
    """Videoyu transkribe eder ve zamanlı transcript JSON dosyasının yolunu döndürür."""
    audio_path = extract_audio(video_path, audio_dir / f"{video_path.stem}.wav")
    wav = load_wav(str(audio_path))
    duration = wav.numel() / SAMPLE_RATE

    speech = detect_speech(wav)
    chunks = merge_segments(speech, max_chunk_s=MAX_CHUNK_S)
    transcribed = transcriber.transcribe_chunks(wav, chunks)

    segments = [
        {
            "id": i,
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "language": seg["language"],
            "text": seg["text"],
        }
        for i, seg in enumerate(transcribed)
    ]
    transcript = {
        "video": video_path.name,
        "duration_s": round(duration, 1),
        "model": transcriber.model_name,
        "segments": segments,
    }

    transcript_dir.mkdir(parents=True, exist_ok=True)
    output_path = transcript_dir / f"{video_path.stem}.json"
    output_path.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path