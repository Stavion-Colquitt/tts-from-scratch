# Export and synthesis

All commands below run inside the training image (`Dockerfile.cu128`), CPU only unless stated.

## 1. Build the image

```
docker build -f Dockerfile.cu128 -t tts-scratch:cu128 .
```

## 2. Export the checkpoint to ONNX

```
python -m piper.train.export_onnx \
  --checkpoint "/work/lightning_logs/version_50/checkpoints/epoch=2208-val_mos=4.3781.ckpt" \
  --output-file /work/export_final/en_US-ljspeech-scratch.onnx
```

The export CLI takes only `--checkpoint`, `--output-file` and `--debug`. It finished in about 30 seconds on CPU
and printed `INFO:__main__:Exported model to .../en_US-ljspeech-scratch.onnx`, plus harmless TracerWarnings.

The voice config `en_US-ljspeech-scratch.onnx.json` is the same file that was used during training; copy it next
to the exported model. It says `piper_version 1.5.0` while the inference package used here is 1.8.0; it reads
fine.

Result sizes: `en_US-ljspeech-scratch.onnx` 63,516,050 bytes (60.6 MiB), config 5,036 bytes.

## 3. Synthesise

```
python -m piper -m /work/export_final/en_US-ljspeech-scratch.onnx \
  -c /work/export_final/en_US-ljspeech-scratch.onnx.json -f /work/export_final/samples/s1.wav
```

Text on stdin, one sentence per line. Useful extra flags: `--no-normalize` (keeps the model's own level,
peaks 0.36 to 0.53, no clipped samples), `--output-raw` (16-bit PCM to stdout), `--length-scale`, `--sentence-silence`.

## 4. Level check

On the six sample sentences the raw model output peaked at 0.355 to 0.534 with zero clipped samples, RMS
between -25.8 and -23.2 dBFS. The saved sample wavs are peak-normalised by Piper's default output normalisation,
which is why they peak at 1.0.

## 5. Speed

CPU real-time factor about 0.2 once the ONNX session is warm (about 1.15 s for 5 s of audio). The first
sentence of a run is slower (0.455) because it includes about 0.6 s of session start-up. Not yet benchmarked on
a Raspberry Pi 5.
