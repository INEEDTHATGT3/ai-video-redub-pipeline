import os
import time
import subprocess
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

WATCH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input")
PIPELINE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py")

class VideoHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        
        file_path = event.src_path
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext in ['.mp4', '.mkv', '.mov']:
            print(f"[DETECTED] New video file: {file_path}")
            self.wait_for_file_transfer(file_path)
            self.execute_pipeline(file_path)

    def wait_for_file_transfer(self, file_path):
        historical_size = -1
        while True:
            try:
                current_size = os.path.getsize(file_path)
                if current_size == historical_size and current_size > 0:
                    with open(file_path, 'rb'):
                        pass
                    print("[TRANSFER COMPLETE] File is ready for processing.")
                    break
            except (OSError, PermissionError):
                pass
            historical_size = os.path.getsize(file_path)
            time.sleep(2)

    def execute_pipeline(self, file_path):
        print("[STARTING PIPELINE] Running core processing script...")
        try:
            result = subprocess.run(
                ["python", PIPELINE_SCRIPT, "--input", file_path],
                check=True,
                capture_output=True,
                text=True
            )
            print("[PIPELINE SUCCESS]\n", result.stdout)
            self.shutdown_system()
        except subprocess.CalledProcessError as e:
            print("[PIPELINE ERROR]\n", e.stderr)

    def shutdown_system(self):
        print("[SHUTDOWN] Processing finished. Shutting down system in 60 seconds...")
        os.system("shutdown /s /t 60")

if __name__ == "__main__":
    os.makedirs(WATCH_DIR, exist_ok=True)
    event_handler = VideoHandler()
    observer = Observer()
    observer.schedule(event_handler, path=WATCH_DIR, recursive=False)
    observer.start()
    print(f"[ACTIVE] Watching folder: {WATCH_DIR}. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

