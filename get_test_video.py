import urllib.request
import os

url = "https://www.w3schools.com/html/mov_bbb.mp4" # Standard test file
output_dir = r"C:\WORK\VideoPipeline\input"
output_path = os.path.join(output_dir, "test_video.mp4")

os.makedirs(output_dir, exist_ok=True)
print("Downloading test video...")
urllib.request.urlretrieve(url, output_path)
print(f"Success! Test video saved to: {output_path}")
