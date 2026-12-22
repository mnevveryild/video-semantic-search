import sys
import time
import wave

import torch
from qwen_asr import Qwen3ASRModel

DEFAULT_AUDIO = "data/audio/christmas.wav"
GB = 1024 ** 3


def audio_duration(path: str) -> float:
    with wave.open(path, "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def main() -> None:
    audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO
    duration = audio_duration(audio_path)

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16, #Sayıların bellekte kaç bit ile saklanacağı.
        device_map="cuda:0",#Modeli ilk GPU'ya yerleştirir
        max_inference_batch_size=1,#Aynı anda kaç ses parçasının birlikte işleneceği. Büyütmek hızlandırır ama VRAM yer. VAD ile parçalara bölünce bunu kademeli artırıp hız kazanabileceğiz. Bu güçlü bir optimizasyon fırsatı.
        max_new_tokens=1024,#Modelin üretebileceği token sayısı üst sınırı
    )
    load_time = time.perf_counter() - start

    start = time.perf_counter()
    results = model.transcribe(audio=audio_path, language=None)
    torch.cuda.synchronize() #PyTorch'un tensörler için ayırdığı bellek
    transcribe_time = time.perf_counter() - start

    result = results[0]
    print(f"Dil: {result.language}")
    print(f"Metin: {result.text}")
    print("-" * 40)
    print(f"Ses süresi     : {duration:.1f} sn")
    print(f"Yükleme süresi : {load_time:.1f} sn")
    print(f"Transkripsiyon : {transcribe_time:.1f} sn")
    print(f"RTF            : {transcribe_time / duration:.3f}")
    print(f"Tepe VRAM      : {torch.cuda.max_memory_allocated() / GB:.2f} GB")


if __name__ == "__main__":
    main()