# Start the from-scratch TTS run on GPU 0 (RTX 4060 since Nov 18) in Docker. Checkpoints + logs land in this folder
# (lightning_logs\version_N\checkpoints\last.ckpt is rewritten every epoch); the preprocessing cache lives in the
# docker volume tts_cache (fast Linux disk). Resume after a crash/reboot with resume_tts.ps1.
param([int]$Epochs = 2700, [int]$Batch = 16)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
docker rm -f tts-lj 2>$null | Out-Null
docker run -d --name tts-lj --gpus all -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=0 --shm-size 4g `
  -v tts_data:/lj:ro -v "${here}:/work" -v tts_cache:/cache `
  tts-scratch:local sh -c "python -m piper.train fit --seed_everything 0 \
    --data.voice_name en_US-ljspeech-scratch --data.csv_path /work/metadata_8h.csv --data.audio_dir /lj/LJSpeech-1.1/wavs \
    --data.espeak_voice en-us --data.cache_dir /cache --data.config_path /work/en_US-ljspeech-scratch.onnx.json \
    --data.batch_size $Batch --data.num_workers 4 --data.validation_split 0.03 --data.length_bucketing true --data.num_test_examples 5 \
    --model.sample_rate 22050 --trainer.max_epochs $Epochs --trainer.precision 16-mixed \
    --trainer.accelerator gpu --trainer.devices 1 2>&1 | tee -a /work/train.log"
"started $(Get-Date) epochs=$Epochs batch=$Batch" | Out-File (Join-Path $here 'run_tts.log') -Append
