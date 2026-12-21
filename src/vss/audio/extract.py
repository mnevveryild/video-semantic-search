import shutil
import subprocess
from pathlib import Path


def extract_audio(video_path: Path, output_path: Path, sample_rate: int = 16000) -> Path:

    if not video_path.exists():
        raise FileExistsError(f"video bulunamadı: {video_path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg PATH'te bulunamadı.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [ 
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg başarısız (kod {result.returncode}): {result.stderr.strip()}"
        )

    return output_path