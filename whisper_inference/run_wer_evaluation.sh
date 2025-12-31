#!/bin/bash

# Whisper WER Evaluation Batch Script
# Evaluates multiple datasets with multiple Whisper models

# Configuration
LANGUAGE="el"
WHISPER_MODELS=("medium" "large-v2" "large-v3")
DATASETS=(
    "ilsp/aperathiot-speech-corpus"
    #"ilsp/lesbian-speech-corpus"
    #"ilsp/cretan-extended-speech-corpus"
    #"ilsp/cretan-west-speech-corpus"
)

# Create output directory
OUTPUT_DIR="wer_results"
mkdir -p "$OUTPUT_DIR"

# Log file for overall progress
PROGRESS_LOG="$OUTPUT_DIR/batch_progress.log"
echo "Starting batch WER evaluation at $(date)" | tee "$PROGRESS_LOG"
echo "============================================" | tee -a "$PROGRESS_LOG"

# Counter for progress tracking
total_runs=$((${#WHISPER_MODELS[@]} * ${#DATASETS[@]}))
current_run=0

# Loop through each Whisper model
for model in "${WHISPER_MODELS[@]}"; do
    echo "" | tee -a "$PROGRESS_LOG"
    echo "Processing Whisper model: $model" | tee -a "$PROGRESS_LOG"
    echo "-------------------------------------------" | tee -a "$PROGRESS_LOG"
    
    # Loop through each dataset
    for dataset in "${DATASETS[@]}"; do
        ((current_run++))
        
        # Extract dataset short name for file naming
        dataset_name=$(echo "$dataset" | sed 's|ilsp/||' | sed 's|-speech-corpus||')
        
        # Create results filename
        results_file="${OUTPUT_DIR}/${dataset_name}_${model}_wer.json"
        log_file="${OUTPUT_DIR}/${dataset_name}_${model}.log"
        
        echo "" | tee -a "$PROGRESS_LOG"
        echo "[$current_run/$total_runs] Processing: $dataset with $model" | tee -a "$PROGRESS_LOG"
        echo "  Output: $results_file" | tee -a "$PROGRESS_LOG"
        echo "  Log: $log_file" | tee -a "$PROGRESS_LOG"
        echo "  Started at: $(date)" | tee -a "$PROGRESS_LOG"
        
        # Run the transcription and WER computation
        python transcribe_and_compute_wer.py \
            --dataset "$dataset" \
            --whisper-model "$model" \
            --language "$LANGUAGE" \
            --results "$results_file" \
            > "$log_file" 2>&1
        
        # Check exit status
        if [ $? -eq 0 ]; then
            echo "  ✓ Completed successfully at $(date)" | tee -a "$PROGRESS_LOG"
        else
            echo "  ✗ Failed with error - check $log_file" | tee -a "$PROGRESS_LOG"
        fi
    done
done

echo "" | tee -a "$PROGRESS_LOG"
echo "============================================" | tee -a "$PROGRESS_LOG"
echo "Batch evaluation completed at $(date)" | tee -a "$PROGRESS_LOG"
echo "All results saved in: $OUTPUT_DIR" | tee -a "$PROGRESS_LOG"

# Create summary report
echo "" | tee -a "$PROGRESS_LOG"
echo "Generated files:" | tee -a "$PROGRESS_LOG"
ls -lh "$OUTPUT_DIR"/*.json | tee -a "$PROGRESS_LOG"
