import platform
import shutil
import subprocess
import sys

GB = 1024 ** 3


def load_torch():
    """torch'u içe aktarır. Başarısızsa (None, hata mesajı) döndürür."""
    try:
        import torch
        return torch, None
    except (ImportError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def check_python() -> tuple[bool, str]:
    return True, platform.python_version()


def check_cuda(torch) -> tuple[bool, str]:
    if torch.cuda.is_available():
        return True, f"available (build CUDA {torch.version.cuda})"
    return False, "NOT available"


def check_gpu(torch) -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "GPU bulunamadı"
    return True, torch.cuda.get_device_name(0)


def check_vram(torch) -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "VRAM okunamadı"
    free, total = torch.cuda.mem_get_info()
    return True, f"{total / GB:.1f} GB toplam, {free / GB:.1f} GB boş"


def check_ffmpeg() -> tuple[bool, str]:
    path = shutil.which("ffmpeg")
    if path is None:
        return False, "PATH'te bulunamadı"
    try:
        result = subprocess.run(
            [path, "-version"], capture_output=True, text=True
        )
    except OSError as exc:
        return False, f"çalıştırılamadı: {exc}"
    if result.returncode != 0 or not result.stdout:
        return False, f"çalıştırılamadı (kod {result.returncode})"
    return True, f"{path} ({result.stdout.splitlines()[0]})"


def main() -> int:
    torch, torch_error = load_torch()

    results = [("Python", *check_python())]
    if torch is None:
        results.append(("torch", False, torch_error))
        for label in ("CUDA", "GPU", "VRAM"):
            results.append((label, False, "torch yüklenemediği için atlandı"))
    else:
        results.append(("torch", True, torch.__version__))
        results.append(("CUDA", *check_cuda(torch)))
        results.append(("GPU", *check_gpu(torch)))
        results.append(("VRAM", *check_vram(torch)))
    results.append(("FFmpeg", *check_ffmpeg()))

    for label, ok, message in results:
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {label:<7}: {message}")

    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())