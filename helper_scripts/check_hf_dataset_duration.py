import os

import librosa
import pandas as pd

# Load the parquet files
df_train = pd.read_parquet("train.parquet")
df_val = pd.read_parquet("validation.parquet")
df_test = pd.read_parquet("test.parquet")


# Calculate total duration using the audio paths
def get_total_duration(df):
    total_seconds = 0
    for audio_dict in df["audio"]:
        audio_path = os.path.join("..", audio_dict["path"])
        duration = librosa.get_duration(path=audio_path)
        total_seconds += duration
    return total_seconds


train_duration = get_total_duration(df_train)
val_duration = get_total_duration(df_val)
test_duration = get_total_duration(df_test)
total_duration = train_duration + val_duration + test_duration

print(
    f"Train: {int(train_duration//3600)}h {int((train_duration%3600)//60)}m {int(train_duration%60)}s ({len(df_train)} files)"
)
print(
    f"Validation: {int(val_duration//3600)}h {int((val_duration%3600)//60)}m {int(val_duration%60)}s ({len(df_val)} files)"
)
print(
    f"Test: {int(test_duration//3600)}h {int((test_duration%3600)//60)}m {int(test_duration%60)}s ({len(df_test)} files)"
)
print(
    f"Total: {int(total_duration//3600)}h {int((total_duration%3600)//60)}m {int(total_duration%60)}s ({len(df_train) + len(df_val) + len(df_test)} files)"
)
