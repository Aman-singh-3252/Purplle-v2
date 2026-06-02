import cv2
import numpy as np
import subprocess
import os

print("--- Step 1: Generating a 3-second Mock CCTV Video Clip (sample_entry.mp4) ---")
# 15 fps for 3 seconds = 45 frames
width, height = 1920, 1080
fps = 15.0

# Setup VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_filename = "sample_entry.mp4"
out = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

print("Drawing simulated retail frames with moving shoppers...")
for frame_idx in range(45):
    # Create black frame represent background
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Draw static zone lines
    # ENTRY zone line at y=864
    cv2.line(frame, (0, 864), (1920, 864), (255, 178, 102), 2)
    cv2.putText(frame, "ENTRY ZONE", (100, 950), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 178, 102), 2)
    cv2.putText(frame, "FOH ZONE", (100, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (147, 245, 108), 2)
    
    # Simulate a shopper entering from the bottom and walking up
    # Frame 0: y=1000 (inside ENTRY)
    # Frame 44: y=300 (inside FOH)
    shopper_y = int(1000 - (frame_idx * (700 / 44)))
    shopper_x = 960
    
    # Draw shopper (a red dot representing their head/body crop, green outline)
    cv2.circle(frame, (shopper_x, shopper_y), 40, (0, 0, 255), -1) # Red body
    cv2.circle(frame, (shopper_x, shopper_y + 80), 10, (0, 255, 0), -1) # Feet at bottom
    
    out.write(frame)

out.release()
print(f"Success! Mock retail CCTV clip saved as '{video_filename}' in {os.getcwd()}")

print("\n--- Step 2: Running detect.py on the Simulated Video ---")
# Clear previous outputs
if os.path.exists("events.jsonl"):
    try:
        os.remove("events.jsonl")
    except:
        pass

# Run detect.py inside the pipeline directory
# Usage: python detect.py <video_path> <camera_id> [store_id]
cmd = ["python", "pipeline/detect.py", "sample_entry.mp4", "CAM_ENTRY_01"]
print(f"Executing: {' '.join(cmd)}")

result = subprocess.run(cmd, capture_output=True, text=True)
print("\n[STDOUT OUTPUT]:")
print(result.stdout)
if result.stderr:
    print("[STDERR OUTPUT]:")
    print(result.stderr)

print("\n--- Step 3: Verifying the Generated events.jsonl Stream ---")
if os.path.exists("events.jsonl"):
    print("Events generated successfully! Showing entries in events.jsonl:\n")
    with open("events.jsonl", "r") as f:
        for line in f:
            print(line.strip())
else:
    print("[ERROR] events.jsonl was not generated.")
