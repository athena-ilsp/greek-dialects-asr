#!/usr/bin/env python3
import argparse
import csv
import os
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from jiwer import wer, cer
from asr_text_normalizer.normalizer import normalize_string

# Optional: for CSV path loading
try:
    import soundfile as sf
except Exception:
    sf = None


# -------------------------
# Text utils
# -------------------------
def normalize(text_str: str, lang_code: Optional[str] = None) -> str:
    return normalize_string(
        txt=text_str or "",
        lang=lang_code,
        do_lowercase=True,
        remove_accents=False,
        lexicalize_dates_and_numbers=True if lang_code else False,
        remove_punctuation=True,
    )

def compute_wer_and_cer(reference: str, hypothesis: str) -> Tuple[Optional[float], Optional[float]]:
    if not reference or not reference.strip():
        return None, None
    return wer(reference=reference, hypothesis=hypothesis), cer(reference=reference, hypothesis=hypothesis)


# -------------------------
# Audio utils
# -------------------------
def ensure_float32(x: np.ndarray) -> np.ndarray:
    if isinstance(x, np.ndarray) and x.dtype != np.float32:
        return x.astype(np.float32)
    return x

def get_audio_array_and_sr(audio_data: Any) -> Tuple[np.ndarray, int]:
    """
    Accepts:
      - dict: {"array": np.ndarray, "sampling_rate": int, ...}
      - np.ndarray: assumes 16k
    """
    if isinstance(audio_data, dict):
        arr = audio_data["array"]
        sr = int(audio_data.get("sampling_rate", 16000))
    else:
        arr = audio_data
        sr = 16000
    arr = ensure_float32(np.asarray(arr))
    # If stereo, make mono
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1).astype(np.float32)
    return arr, sr

def chunk_audio(arr: np.ndarray, sr: int, chunk_s: float = 30.0, overlap_s: float = 2.0) -> List[np.ndarray]:
    """
    Chunk long audio to avoid huge memory / feature tensors.
    Whisper models are typically trained around 30s windows.
    """
    if chunk_s <= 0:
        return [arr]

    chunk_len = int(chunk_s * sr)
    overlap = int(overlap_s * sr)
    if len(arr) <= chunk_len:
        return [arr]

    chunks = []
    start = 0
    while start < len(arr):
        end = min(start + chunk_len, len(arr))
        chunks.append(arr[start:end])
        if end == len(arr):
            break
        start = max(0, end - overlap)
    return chunks

def approx_duration_s(audio_data: Any) -> float:
    arr, sr = get_audio_array_and_sr(audio_data)
    return float(len(arr)) / float(sr)


# -------------------------
# Safe batched HF Whisper evaluator
# -------------------------
class SafeWhisperHF:
    def __init__(self, model_name: str, language: Optional[str], device_pref: str = "auto"):
        from transformers import AutoModelForSpeechSeq2Seq, WhisperProcessor

        self.device, self.torch_dtype = self._pick_device_and_dtype(device_pref)

        # Performance knobs
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_name,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(self.device)

        self.language = language

        # Forced prompt ids for language/task, when language is known
        self.forced_decoder_ids = None
        if language:
            try:
                self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=language, task="transcribe")
            except Exception:
                self.forced_decoder_ids = None

    def _pick_device_and_dtype(self, device_pref: str) -> Tuple[str, torch.dtype]:
        if device_pref == "cuda" and torch.cuda.is_available():
            return "cuda:0", torch.float16
        if device_pref == "mps" and torch.backends.mps.is_available():
            # MPS generally prefers fp16 for speed; fp32 is safer if you hit strange issues
            return "mps", torch.float16
        if device_pref == "cpu":
            return "cpu", torch.float32

        # auto
        if torch.cuda.is_available():
            return "cuda:0", torch.float16
        if torch.backends.mps.is_available():
            return "mps", torch.float16
        return "cpu", torch.float32

    @staticmethod
    def _is_oom(e: BaseException) -> bool:
        msg = str(e).lower()
        return ("out of memory" in msg) or ("cuda oom" in msg) or ("mps" in msg and "memory" in msg)

    def transcribe_batch_safe(
        self,
        audio_items: List[Any],
        init_batch_size: int,
        min_batch_size: int = 1,
        chunk_s: float = 30.0,
        overlap_s: float = 2.0,
        max_new_tokens: int = 128,
    ) -> List[str]:
        """
        Returns a transcription per item. Each item can be dict audio or ndarray.
        If an item is long, it is chunked and concatenated.
        Uses dynamic batch resizing on OOM.
        """
        # Pre-chunk to keep memory bounded
        expanded = []  # list of (orig_index, chunk_index, audio_array, sr)
        for i, item in enumerate(audio_items):
            arr, sr = get_audio_array_and_sr(item)
            chunks = chunk_audio(arr, sr, chunk_s=chunk_s, overlap_s=overlap_s)
            for ci, c in enumerate(chunks):
                expanded.append((i, ci, c, sr))

        # Sort by chunk length to reduce padding waste
        expanded.sort(key=lambda t: len(t[2]))

        # We will decode chunk texts, then stitch by orig_index
        chunk_texts: Dict[Tuple[int, int], str] = {}

        bs = init_batch_size
        pos = 0

        while pos < len(expanded):
            cur = expanded[pos : pos + bs]
            arrays = [t[2] for t in cur]
            sr = cur[0][3]

            try:
                with torch.inference_mode():
                    inputs = self.processor(
                        arrays,
                        sampling_rate=sr,
                        return_tensors="pt",
                        padding=True,
                    )
                    feats = inputs.input_features.to(self.device)

                    gen_kwargs = {
                        "max_new_tokens": max_new_tokens,
                    }
                    if self.forced_decoder_ids is not None:
                        gen_kwargs["forced_decoder_ids"] = self.forced_decoder_ids

                    # Autocast helps on CUDA; on MPS it may be ignored / behave differently but is usually okay.
                    if self.device.startswith("cuda"):
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            pred_ids = self.model.generate(feats, **gen_kwargs)
                    else:
                        pred_ids = self.model.generate(feats, **gen_kwargs)

                    texts = self.processor.batch_decode(pred_ids, skip_special_tokens=True)

                for (i, ci, _, _), txt in zip(cur, texts):
                    chunk_texts[(i, ci)] = txt

                pos += bs

            except RuntimeError as e:
                if not self._is_oom(e) or bs <= min_batch_size:
                    raise

                # OOM -> reduce batch size and retry
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

                bs = max(min_batch_size, bs // 2)
                print(f"[OOM] Reducing batch size to {bs} and retrying...")

        # Stitch chunks back per original item
        out = []
        for i in range(len(audio_items)):
            # chunks are numbered 0..k-1
            parts = []
            ci = 0
            while (i, ci) in chunk_texts:
                parts.append(chunk_texts[(i, ci)].strip())
                ci += 1
            out.append(" ".join([p for p in parts if p]))
        return out


# -------------------------
# Dataset loaders
# -------------------------
def load_csv_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def load_audio_from_path(path: str) -> Dict[str, Any]:
    if sf is None:
        raise RuntimeError("soundfile is required for --csv-dataset paths. `pip install soundfile`")
    arr, sr = sf.read(path)
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    return {"array": ensure_float32(arr), "sampling_rate": int(sr), "path": path}

def load_hf_like_dataset(dataset_path: str, split: str):
    if dataset_path.endswith(".parquet"):
        df = pd.read_parquet(dataset_path)
        # Expect columns: audio, normalized_text (like your code)
        return {"audio": df["audio"].tolist(), "normalized_text": df["normalized_text"].tolist()}, len(df)
    if os.path.isdir(dataset_path):
        ds = load_dataset(dataset_path, split=split)
        return ds, len(ds)
    ds = load_dataset(dataset_path, split=split)
    return ds, len(ds)


# -------------------------
# Main evaluation
# -------------------------
def evaluate_hf_dataset(
    model: SafeWhisperHF,
    dataset_path: str,
    split: str,
    out_csv: str,
    language: str,
    init_batch_size: int,
    chunk_s: float,
    overlap_s: float,
):
    ds, n = load_hf_like_dataset(dataset_path, split=split)
    print(f"Loaded {n} examples from {dataset_path} [{split}]")

    # Build items with durations so we can sort
    items = []
    for i in range(n):
        audio = ds["audio"][i]
        ref = ds["normalized_text"][i]
        dur = approx_duration_s(audio)
        items.append((i, dur, audio, ref))

    items.sort(key=lambda x: x[1])  # shortest first

    # Evaluate in batches
    results = [None] * n

    step = 0
    bs = init_batch_size
    idx = 0

    while idx < n:
        batch = items[idx : idx + bs]
        audios = [b[2] for b in batch]

        try:
            texts = model.transcribe_batch_safe(
                audios,
                init_batch_size=bs,
                min_batch_size=1,
                chunk_s=chunk_s,
                overlap_s=overlap_s,
                max_new_tokens=128,
            )
        except RuntimeError as e:
            # If we fail even at bs=1, re-raise
            raise

        for (orig_i, _, _audio, ref), hyp in zip(batch, texts):
            hyp_n = normalize(hyp, lang_code=language)
            if hyp_n == "υπότιτλοι authorwave":
                hyp_n = ""

            ref_n = ref if ref == normalize(ref, lang_code=language) else normalize(ref, lang_code=language)

            w, c = compute_wer_and_cer(ref_n, hyp_n)
            results[orig_i] = (ref_n, hyp_n, w, c)

        idx += bs
        step += 1
        if step % 10 == 0:
            print(f"Processed {idx}/{n}...")

    # Write + aggregate
    total_w = total_c = 0.0
    count = 0
    skipped = 0

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["idx", "reference", "transcription", "wer", "cer"])

        for i, r in enumerate(results):
            if r is None:
                continue
            ref_n, hyp_n, w, c = r
            if w is None:
                skipped += 1
                continue
            wr.writerow([i, ref_n, hyp_n, f"{w:.4f}", f"{c:.4f}"])
            total_w += w
            total_c += c
            count += 1

    if count:
        print(f"WER: {100.0 * total_w / count:.2f}% | CER: {100.0 * total_c / count:.2f}% | skipped: {skipped}")
    print(f"Saved: {out_csv}")

def evaluate_csv_dataset(
    model: SafeWhisperHF,
    csv_path: str,
    out_csv: str,
    language: str,
    init_batch_size: int,
    chunk_s: float,
    overlap_s: float,
):
    rows = load_csv_rows(csv_path)
    print(f"Loaded {len(rows)} rows from {csv_path}")

    # Load audio + refs, compute durations, sort by duration
    items = []
    for i, row in enumerate(rows):
        p = row["path"]
        ref = row["sentence"]
        audio = load_audio_from_path(p)
        dur = approx_duration_s(audio)
        items.append((i, dur, audio, ref, p))

    items.sort(key=lambda x: x[1])

    results = [None] * len(rows)

    idx = 0
    step = 0
    bs = init_batch_size

    while idx < len(items):
        batch = items[idx : idx + bs]
        audios = [b[2] for b in batch]

        texts = model.transcribe_batch_safe(
            audios,
            init_batch_size=bs,
            min_batch_size=1,
            chunk_s=chunk_s,
            overlap_s=overlap_s,
            max_new_tokens=128,
        )

        for (orig_i, _dur, _audio, ref, path), hyp in zip(batch, texts):
            ref_n = normalize(ref, lang_code=language)
            hyp_n = normalize(hyp, lang_code=language)
            if hyp_n == "υπότιτλοι authorwave":
                hyp_n = ""

            w, c = compute_wer_and_cer(ref_n, hyp_n)
            results[orig_i] = (path, ref_n, hyp_n, w, c)

        idx += bs
        step += 1
        if step % 10 == 0:
            print(f"Processed {idx}/{len(items)}...")

    total_w = total_c = 0.0
    count = 0
    skipped = 0

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "reference", "transcription", "wer", "cer"])

        for r in results:
            if r is None:
                continue
            path, ref_n, hyp_n, w, c = r
            if w is None:
                skipped += 1
                continue
            wr.writerow([path, ref_n, hyp_n, f"{w:.4f}", f"{c:.4f}"])
            total_w += w
            total_c += c
            count += 1

    if count:
        print(f"WER: {100.0 * total_w / count:.2f}% | CER: {100.0 * total_c / count:.2f}% | skipped: {skipped}")
    print(f"Saved: {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, help="HF Whisper model name or path (e.g. openai/whisper-large-v3)")
    ap.add_argument("--language", default="el")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])

    ap.add_argument("--dataset", type=str, help="HF dataset name/path or .parquet")
    ap.add_argument("--split", default="test")

    ap.add_argument("--csv-dataset", type=str, help="CSV with columns: path,sentence")
    ap.add_argument("--results", default="results_safe.csv")

    ap.add_argument("--batch-size", type=int, default=16, help="Initial batch size (auto-shrinks on OOM)")
    ap.add_argument("--chunk-s", type=float, default=30.0, help="Chunk length seconds (0 disables chunking)")
    ap.add_argument("--overlap-s", type=float, default=2.0, help="Chunk overlap seconds")
    args = ap.parse_args()

    if not args.dataset and not args.csv_dataset:
        ap.error("Provide either --dataset or --csv-dataset")

    model = SafeWhisperHF(args.model_name, language=args.language, device_pref=args.device)

    if args.csv_dataset:
        evaluate_csv_dataset(
            model=model,
            csv_path=args.csv_dataset,
            out_csv=args.results,
            language=args.language,
            init_batch_size=args.batch_size,
            chunk_s=args.chunk_s,
            overlap_s=args.overlap_s,
        )
    else:
        evaluate_hf_dataset(
            model=model,
            dataset_path=args.dataset,
            split=args.split,
            out_csv=args.results,
            language=args.language,
            init_batch_size=args.batch_size,
            chunk_s=args.chunk_s,
            overlap_s=args.overlap_s,
        )

if __name__ == "__main__":
    main()

