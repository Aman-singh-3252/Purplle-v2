#!/bin/bash

# Ensure we are in the pipeline directory
cd "$(dirname "$0")"

# Define mappings from video file to logical camera ID
declare -A CAM_MAPPING
CAM_MAPPING["CAM 1.mp4"]="CAM_ENTRY_01"
CAM_MAPPING["CAM 2.mp4"]="CAM_FLOOR_01"
CAM_MAPPING["CAM 3.mp4"]="CAM_BILLING_01"
CAM_MAPPING["CAM 4.mp4"]="CAM_FLOOR_01"
CAM_MAPPING["CAM 5.mp4"]="CAM_FLOOR_01"

DATASET_DIR="../dataset/CCTV Footage"

# Create or clear output events file
> events.jsonl

echo "Starting Detection Pipeline..."

for VIDEO_FILE in "$DATASET_DIR"/*.mp4; do
    BASENAME=$(basename "$VIDEO_FILE")
    CAM_ID=${CAM_MAPPING["$BASENAME"]}
    
    if [ -z "$CAM_ID" ]; then
        CAM_ID="CAM_FLOOR_01" # fallback
    fi
    
    echo "Processing $BASENAME as $CAM_ID..."
    # Note: On windows, we might need to invoke python through venv or just `python`
    python detect.py "$VIDEO_FILE" "$CAM_ID"
done

echo "Pipeline finished. Events saved to pipeline/events.jsonl."
