#!/bin/bash

# Minimum duration in seconds
MIN_DURATION=30

# Recursively find all .wav files
find . -type f -iname "*.wav" | while read -r file; do
    # Use ffprobe to get the duration in seconds
    duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$file")
    
    # Round duration to integer (remove decimal)
    duration_int=${duration%.*}
    
    # Check if duration is greater than MIN_DURATION
    if [ "$duration_int" -gt "$MIN_DURATION" ]; then
        echo "File longer than $MIN_DURATION seconds: $file ($duration_int s)"
    fi
done
