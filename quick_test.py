import os
import sys

# Inject paths
import nvidia.cublas_cu11 as nvidia_cublas_cu11 # type: ignore
import nvidia.cudnn_cu11 as nvidia_cudnn_cu11 # type: ignore
os.environ["PATH"] = os.path.dirname(nvidia_cublas_cu11.__file__) + os.pathsep + os.path.dirname(nvidia_cudnn_cu11.__file__) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel
import requests

print("[1] Verifying Whisper GPU compatibility...")
try:
    model = WhisperModel("tiny", device="cuda", compute_type="float16")
    print(" -> SUCCESS: Whisper successfully allocated memory on your RTX 3050 GPU!")
except Exception as e:
    print(f" -> FAIL: GPU allocation failed: {e}")
    
print("[2] Verifying Ollama local server connection...")
try:
    res = requests.post("http://localhost:11434/api/generate", json={"model": "llama3", "prompt": "test", "stream": False}, timeout=5)
    if res.status_code == 200:
        print(" -> SUCCESS: Local Llama 3 is active and responding!")
except Exception as e:
    print(f" -> FAIL: Could not connect to Ollama: {e}")
