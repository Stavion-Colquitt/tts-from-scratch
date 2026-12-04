"""Pick a fixed ~8 h subset of LJSpeech 1.1 (public domain) for a from-scratch VITS run.

Why 8 h and not the full 24 h: VITS run length is set in epochs (each epoch the decoder sees one ~0.37 s
window per clip), and ~150 passes over the waveform is about the from-scratch minimum. Time per epoch grows
with hours of audio, so 24 h would take months on a small GPU; ~8 h at ~150 passes is roughly two weeks.
Same seed -> same subset every time.

Usage:
    set LJSPEECH_DIR=D:\\Datasets\\ljspeech\\LJSpeech-1.1
    python make_subset.py [hours]

    or: python make_subset.py 8 --ljspeech-dir /path/to/LJSpeech-1.1

The LJSpeech-1.1 folder must contain metadata.csv and wavs/. The selection is frozen in metadata_8h.csv
(5,287 clips, ~8 h) so the run is reproducible without re-running this script.
"""
import argparse
import csv
import os
import random

import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("hours", nargs="?", type=float, default=8.0, help="target hours of audio (default 8)")
ap.add_argument("--ljspeech-dir", default=os.environ.get("LJSPEECH_DIR", "LJSpeech-1.1"),
                help="path to the LJSpeech-1.1 folder (or set LJSPEECH_DIR)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "metadata_8h.csv"),
                help="output CSV path")
args = ap.parse_args()

rows = [r for r in csv.reader(open(os.path.join(args.ljspeech_dir, "metadata.csv"), encoding="utf-8"),
                              delimiter="|", quoting=csv.QUOTE_NONE)]
random.Random(0).shuffle(rows)
total, keep = 0.0, []
for r in rows:
    duration = sf.info(os.path.join(args.ljspeech_dir, "wavs", r[0] + ".wav")).duration
    if not 1.0 <= duration <= 12.0:
        continue  # skip the long tail (padding cost) and fragments
    keep.append((r[0] + ".wav", r[2].strip()))
    total += duration
    if total >= args.hours * 3600:
        break
keep.sort()
with open(args.out, "w", encoding="utf-8", newline="") as f:
    for name, text in keep:
        f.write(f"{name}|{text}\n")
mean = total / len(keep)
print(f"{len(keep)} clips, {total / 3600:.2f} h, mean {mean:.2f} s -> {args.out}")
print(f"epochs for 150 passes: {round(150 * mean / 0.37)}")
