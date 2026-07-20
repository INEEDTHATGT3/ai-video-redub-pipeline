import os
import sys
import argparse
import shutil
import subprocess
import json
import re
import requests
import asyncio
import edge_tts

# Directory Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(BASE_DIR, "temp")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OLLAMA_API_URL = "http://localhost:11434/api/generate"
XTTS_API_URL = "http://127.0.0.1:8000/tts"
SPEAKER_REFERENCE = os.path.join(BASE_DIR, "dhruv_voice.wav")

# Ensure directories exist
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_media_duration(file_path):
    """Retrieves the exact duration of any media file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return float(result.stdout.strip())

def has_audio_stream(video_path):
    """Checks if the video file contains an audio stream."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return "audio" in result.stdout.lower()

def clean_temp_dir():
    """Wipes the temp directory to prepare for a clean run."""
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR, exist_ok=True)

def extract_audio(video_path, output_audio_path):
    """Extracts raw audio, or generates a silent placeholder if no audio stream exists."""
    os.makedirs(os.path.dirname(output_audio_path), exist_ok=True)
    
    if has_audio_stream(video_path):
        print("[1/5] Extracting audio stream from video...")
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", output_audio_path
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    else:
        print("[1/5] WARNING: No audio stream detected. Generating silent placeholder...")
        duration = get_media_duration(video_path)
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-t", str(duration), output_audio_path
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)

def transcribe_audio_cpu(audio_path):
    """Transcribes audio on CPU using Faster-Whisper with INT8 quantization."""
    print("[2/5] Transcribing audio on CPU...")
    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_path, beam_size=5)
    
    transcribed_segments = []
    for segment in segments:
        transcribed_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip()
        })
    return transcribed_segments

def write_transcript_for_editing(segments, filepath):
    """Writes segments to a clean, human-editable text file."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("# === INSTRUCTIONS ===\n")
        f.write("# 1. Edit ONLY the text to the right of the '|' symbol.\n")
        f.write("# 2. Do NOT modify the timestamps inside the brackets [start -> end].\n")
        f.write("# 3. Save (Ctrl+S) and close this Notepad window to resume the pipeline.\n")
        f.write("# ====================\n\n")
        for seg in segments:
            f.write(f"[{seg['start']:.2f} -> {seg['end']:.2f}] | {seg['text']}\n")

def parse_edited_transcript(filepath):
    """Parses the edited text file back into structured segments."""
    segments = []
    pattern = re.compile(r"^\[([\d.]+) -> ([\d.]+)\]\s*\|\s*(.*)$")
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str or line_str.startswith("#"):
                continue
            match = pattern.match(line_str)
            if match:
                segments.append({
                    "start": float(match.group(1)),
                    "end": float(match.group(2)),
                    "text": match.group(3).strip()
                })
    return segments

def open_editor_and_wait(filepath):
    """Opens Notepad and blocks execution until the user closes it."""
    print("\n" + "="*60)
    print("[ACTION REQUIRED] Opening transcript in Notepad...")
    print("Please fix any incorrectly interpreted words, save, and close Notepad.")
    print("="*60 + "\n")
    subprocess.run(["notepad.exe", filepath], check=True)

def correct_grammar_ollama(text):
    """Sends transcription segments to local Llama 3 to correct stutters and grammar errors."""
    if not text.strip():
        return ""
    
    prompt = (
        "You are an expert copywriter. Correct all grammatical errors, spelling mistakes, "
        "and remove spoken stutters, filler words (like 'um', 'uh', 'like'), and hesitations "
        "from the input text. Retain the exact original meaning and tone. Do not add any "
        "commentary, explanations, or introductory text. Output ONLY the corrected text.\n\n"
        f"Input: {text}"
    )
    
    try:
        response = requests.post(OLLAMA_API_URL, json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 128
            }
        }, timeout=30)
        if response.status_code == 200:
            return response.json().get("response", "").strip().replace('"', '')
        return text
    except Exception as e:
        print(f"[WARNING] Ollama API call failed: {e}. Using raw text.")
        return text

def unload_ollama_model(model_name="llama3"):
    """Forces Ollama to immediately unload Llama 3 from VRAM to free up memory for local XTTS."""
    print("[VRAM OPTIMIZATION] Sending unload signal to Ollama...")
    try:
        requests.post(OLLAMA_API_URL, json={
            "model": model_name,
            "prompt": "",
            "keep_alive": 0
        }, timeout=5)
        print("[VRAM OPTIMIZATION] Successfully freed GPU memory from Ollama.")
    except Exception as e:
        print(f"[WARNING] Failed to unload Ollama model: {e}")

async def generate_edge_tts_fallback(text, output_path):
    """Fallback high-energy synthesis using Edge-TTS if the local XTTS server is offline."""
    communicate = edge_tts.Communicate(
        text, 
        voice="en-US-AnaNeural",
        rate="+5%",
        pitch="+2Hz"
    )
    await communicate.save(output_path)

def generate_local_xtts(text, output_path):
    """Requests voice synthesis from the local XTTS v2 server on port 8000."""
    data = {
        "text": text,
        "output_path": output_path,
        "speaker_wav": SPEAKER_REFERENCE,
        "language": "en"
    }
    try:
        response = requests.post(XTTS_API_URL, json=data, timeout=90)
        if response.status_code == 200:
            return True
        else:
            print(f"[WARNING] Local XTTS failed (Status: {response.status_code}): {response.text}")
            return False
    except Exception as e:
        print(f"[WARNING] Local XTTS server unreachable: {e}")
        return False

def generate_voice(text, output_path):
    """Attempts local XTTS voice cloning first; falls back to Edge-TTS on failure."""
    success = generate_local_xtts(text, output_path)
    if not success:
        print("[FALLBACK] Using high-energy Edge-TTS engine instead...")
        asyncio.run(generate_edge_tts_fallback(text, output_path))

def build_video_freeze_frame(segments, original_video_path, output_video_path):
    """
    Slices the video and applies dynamic freeze-framing or audio padding 
    to preserve natural 1.0x speech speed without causing visual overlaps.
    """
    print("[4/5] Aligning video segments using Freeze-Frame Injection...")
    concat_list_path = os.path.join(TEMP_DIR, "concat_list.txt")
    
    with open(concat_list_path, "w", encoding="utf-8") as concat_file:
        for idx, seg in enumerate(segments):
            orig_duration = seg["end"] - seg["start"]
            if orig_duration <= 0:
                continue
                
            # Synthesize Constant-Speed AI Voice Segment (XTTS with Edge-TTS Fallback)
            seg_audio_path = os.path.join(TEMP_DIR, f"seg_{idx}_audio.mp3")
            generate_voice(seg["corrected_text"], seg_audio_path)
            
            # Get natural duration of the generated AI voice
            tts_duration = get_media_duration(seg_audio_path)
            
            # Slice the corresponding video segment from the original file
            seg_raw_video_path = os.path.join(TEMP_DIR, f"seg_{idx}_video_raw.mp4")
            cmd_slice = [
                "ffmpeg", "-y", "-ss", f"{seg['start']:.3f}", "-to", f"{seg['end']:.3f}",
                "-i", original_video_path, "-an", "-c:v", "libx264", "-preset", "superfast",
                "-crf", "23", "-r", "25", seg_raw_video_path
            ]
            subprocess.run(cmd_slice, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
            seg_aligned_video_path = os.path.join(TEMP_DIR, f"seg_{idx}_video_aligned.mp4")
            seg_aligned_audio_path = os.path.join(TEMP_DIR, f"seg_{idx}_audio_aligned.wav")
            
            # Apply Alignment Algorithm
            if tts_duration > orig_duration:
                # Video is too short: Freeze the last frame of the video segment to match audio duration
                freeze_duration = tts_duration - orig_duration
                print(f" -> Segment {idx}: Freezing last frame for {freeze_duration:.2f}s")
                
                cmd_freeze = [
                    "ffmpeg", "-y", "-i", seg_raw_video_path,
                    "-vf", f"tpad=stop_mode=clone:stop_duration={freeze_duration}",
                    "-c:v", "libx264", "-preset", "superfast", "-crf", "23", "-r", "25",
                    seg_aligned_video_path
                ]
                subprocess.run(cmd_freeze, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                shutil.copy(seg_audio_path, seg_aligned_audio_path)
                
            else:
                # Audio is too short: Pad the audio with silence to match the original video duration
                print(f" -> Segment {idx}: Padding audio with silence for {orig_duration - tts_duration:.2f}s")
                shutil.copy(seg_raw_video_path, seg_aligned_video_path)
                
                cmd_pad = [
                    "ffmpeg", "-y", "-i", seg_audio_path,
                    "-af", f"apad=whole_dur={orig_duration}",
                    seg_aligned_audio_path
                ]
                subprocess.run(cmd_pad, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
            # Mux the aligned video and audio segments
            seg_final_path = os.path.join(TEMP_DIR, f"seg_{idx}_final.mp4")
            cmd_mux = [
                "ffmpeg", "-y", "-i", seg_aligned_video_path, "-i", seg_aligned_audio_path,
                "-c:v", "copy", "-c:a", "aac", "-shortest", seg_final_path
            ]
            subprocess.run(cmd_mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
            # Write segment to concat list
            safe_path = seg_final_path.replace("\\", "/")
            concat_file.write(f"file '{safe_path}'\n")

    # Concatenate all sub-clips into the final output video
    print("[5/5] Concatenating all aligned clips into the final video...")
    cmd_concat = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list_path,
        "-c", "copy", output_video_path
    ]
    subprocess.run(cmd_concat, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    print(f"[SUCCESS] Processed video saved to: {output_video_path}")

def main():
    parser = argparse.ArgumentParser(description="Automated Video-Speed-Matching AI Pipeline with Local XTTS v2")
    parser.add_argument("--input", required=True, help="Path to input video file")
    args = parser.parse_args()
    
    video_path = args.input
    if not os.path.exists(video_path):
        print(f"[ERROR] Input file does not exist: {video_path}")
        sys.exit(1)
        
    video_name = os.path.basename(video_path)
    output_video_path = os.path.join(OUTPUT_DIR, f"AI_{video_name}")
    raw_audio_path = os.path.join(TEMP_DIR, "raw_extracted_audio.wav")
    edit_txt_path = os.path.join(TEMP_DIR, "edit_transcript.txt")
    
    clean_temp_dir()
    
    try:
        # Step 1: Extract
        extract_audio(video_path, raw_audio_path)
        
        # Step 2: Transcribe
        raw_segments = transcribe_audio_cpu(raw_audio_path)
        
        if not raw_segments:
            print("[INFO] No spoken audio segments detected.")
            return
            
        # Step 3: Interactive Edit Intercept
        write_transcript_for_editing(raw_segments, edit_txt_path)
        open_editor_and_wait(edit_txt_path)
        
        # Read back edited file
        edited_segments = parse_edited_transcript(edit_txt_path)
        print(f"[INFO] Loaded {len(edited_segments)} edited segments.")
        
        # Step 3.5: Run Grammar Correction sequentially on Ollama
        print("[3/5] Running local grammar correction via Ollama...")
        final_segments = []
        for idx, seg in enumerate(edited_segments):
            corrected = correct_grammar_ollama(seg["text"])
            final_segments.append({**seg, "corrected_text": corrected})
            
        # Unload Ollama model immediately to free up 4.8GB VRAM for local XTTS
        unload_ollama_model("llama3")
        
        # Step 4 & 5: Process, Freeze Video and Concat
        build_video_freeze_frame(final_segments, video_path, output_video_path)
        
    finally:
        # Clean up temp folder
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)

if __name__ == "__main__":
    main()
