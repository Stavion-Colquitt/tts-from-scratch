# tts-from-scratch

Training and export pipeline for a Piper (VITS) voice trained **from scratch**: random initialisation, no
fine-tune, no pretrained checkpoint. Single speaker, US English, 22,050 Hz.

Model files, a model card and audio samples are on Hugging Face:
**https://huggingface.co/Stavion-Colquitt/piper-ljspeech-from-scratch**

The ONNX model is deliberately **not** in this repository; download it from the Hugging Face page above.
Audio samples are duplicated here in `samples/` so the results are visible on GitHub.

## Contents

| Path | What it is |
|---|---|
| `Dockerfile.cu128` | Training image: PyTorch 2.7.1 + CUDA 12.8, piper1-gpl pinned to commit `6565650f47648de2fb053f622544e46e32c9d0e7`, train extras and monotonic_align built |
| `run_tts.ps1` | Starts a fresh training run in Docker (Windows PowerShell) |
| `resume_tts.ps1` | Resumes from the newest valid `last.ckpt`, with a checkpoint integrity check and a disk guard |
| `memcap/sitecustomize.py` | Small shim that caps PyTorch's CUDA allocator share, used by `resume_tts.ps1` |
| `make_subset.py` | Builds the fixed ~8 hour LJSpeech subset (`metadata_8h.csv`) with seed 0 |
| `en_US-ljspeech-scratch.onnx.json` | Piper voice config used for training and for the export (sample rate 22,050, espeak `en-us`) |
| `EXPORT.md` | Export and synthesis commands |
| `LICENSE` | GPL-3.0 |
| `NOTICE` | Third-party components and their licenses |

## Facts

- Trained with Piper's own training code, [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl) at
  commit `6565650f47648de2fb053f622544e46e32c9d0e7`.
- Data: a fixed ~8 hour subset of LJSpeech 1.1, 5,287 clips, public domain, one female speaker, US English,
  22,050 Hz (`make_subset.py` built it once with seed 0, clips 1 to 12 seconds, frozen in `metadata_8h.csv`).
- 2,209 epochs at about 854 steps per epoch, on a single consumer GPU at home. Final checkpoint epoch 2208.
- Exported with `python -m piper.train.export_onnx`.
- CPU real-time factor about 0.2 on the CPU in the Docker image (about 1 s of compute per 5 s of audio).
  Target runtime is a Raspberry Pi 5; the model has **not** been benchmarked on the Pi yet.
- Single speaker only, English only, espeak-ng phonemes (`en-us`).

## Metrics, honestly

Piper logs `val_mos` during training, which is the **UTMOS** automatic no-reference MOS predictor over the
validation audio. Final logged value: **4.378**. It is a proxy, not a human listening test, and no human MOS or
intelligibility evaluation was done.

## Known limitation

Uncommon proper names get mispronounced, because espeak-ng guesses their phonemes. The author's own name,
"Stavion", comes out like "Stahvion" ("ah" instead of "ay"). Workaround: respell it phonetically in the input
text, for example "Stayvion".

## License

GPL-3.0, because the model is built with Piper's GPL-3.0 training code. See `LICENSE` and `NOTICE`.
LJSpeech 1.1 is public domain (Keith Ito and Linda Johnson). Piper and espeak-ng are GPL-3.0.
