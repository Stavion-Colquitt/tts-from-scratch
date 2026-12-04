# Continue the TTS run from the newest last.ckpt (same settings; epoch counter and LR schedule come from the checkpoint).
param([int]$Epochs = 2700, [int]$Batch = 16, [int]$Gpu = 0, [string]$Image = 'tts-scratch:local')   # -Image tts-scratch:cu128 for the RTX 5070   # Gpu (PCI bus order, since Nov 18): 0 = RTX 4060, 1 = RTX 5070 (the TTS image's PyTorch predates the 5070: use 0)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
# (Nov 20 2026) A BSOD mid-save left a corrupt last.ckpt and cost ~40 epochs. Now: only resume from a checkpoint
# that passes an integrity check (zip end record present); set broken ones aside (renamed, never deleted);
# fall back to the watchdog's backup copy (ckpt_backup\last_good.ckpt), then to the best val_mel checkpoint.
function CkValid($f) {
    try {
        $fs = [IO.File]::OpenRead($f); $n = [Math]::Min(65536, $fs.Length); $fs.Seek(-$n, 'End') | Out-Null
        $b = New-Object byte[] $n; $fs.Read($b, 0, $n) | Out-Null; $fs.Close()
        for ($i = $n - 22; $i -ge 0; $i--) { if ($b[$i] -eq 0x50 -and $b[$i+1] -eq 0x4B -and $b[$i+2] -eq 5 -and $b[$i+3] -eq 6) { return $true } }
        return $false
    } catch { return $false }
}
$ck = $null
foreach ($c in (Get-ChildItem (Join-Path $here 'lightning_logs') -Recurse -Filter last.ckpt | Sort-Object LastWriteTime -Descending)) {
    if (CkValid $c.FullName) { $ck = $c; break }
    Rename-Item $c.FullName ("last_CORRUPT_{0:yyyyMMdd_HHmmss}.bin" -f $c.LastWriteTime)
    "set aside corrupt checkpoint $($c.FullName)" | Out-File (Join-Path $here 'run_tts.log') -Append
}
if (-not $ck) {
    $bk = Get-Item (Join-Path $here 'ckpt_backup\last_good.ckpt') -ErrorAction SilentlyContinue
    if ($bk -and (CkValid $bk.FullName)) { $ck = $bk }
}
if (-not $ck) {
    $ck = Get-ChildItem (Join-Path $here 'lightning_logs') -Recurse -Filter 'epoch=*-val_mel=*.ckpt' | ? { CkValid $_.FullName } |
        Sort-Object { [double]($_.BaseName -replace '.*val_mel=', '') } | Select-Object -First 1
}
if (-not $ck) { 'no valid checkpoint found: use run_tts.ps1'; exit 1 }
$rel = $ck.FullName.Substring($here.Length + 1).Replace('\', '/')
# (Nov 2026) Disk guard: Piper keeps the top 5 by val_mel AND top 5 by val_mos (807 MB each) per run folder, and every
# restart makes a new folder; that filled C: on Nov 15. Keep only the checkpoint we resume from + the best val_mel one.
$best = Get-ChildItem (Join-Path $here 'lightning_logs') -Recurse -Filter 'epoch=*-val_mel=*.ckpt' | ? Length -gt 0 |
    Sort-Object { [double]($_.BaseName -replace '.*val_mel=', '') } | Select-Object -First 1
Get-ChildItem (Join-Path $here 'lightning_logs') -Recurse -Filter *.ckpt |
    ? { $_.FullName -ne $ck.FullName -and (-not $best -or $_.FullName -ne $best.FullName) } | Remove-Item -Force
docker rm -f tts-lj 2>$null | Out-Null
docker run -d --name tts-lj --gpus all -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=$Gpu -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64 -e PYTHONPATH=/work/memcap -e MEMCAP_FRACTION=0.9 --shm-size 4g `
  -v tts_data:/lj:ro -v "${here}:/work" -v tts_cache:/cache `
  $Image sh -c "sed -i 's/save_top_k=5,/save_top_k=1,/' /piper/src/piper/train/__main__.py && python -m piper.train fit --seed_everything 0 \
    --data.voice_name en_US-ljspeech-scratch --data.csv_path /work/metadata_8h.csv --data.audio_dir /lj/LJSpeech-1.1/wavs \
    --data.espeak_voice en-us --data.cache_dir /cache --data.config_path /work/en_US-ljspeech-scratch.onnx.json \
    --data.batch_size $Batch --data.num_workers 4 --data.validation_split 0.03 --data.length_bucketing true --data.num_test_examples 5 \
    --model.sample_rate 22050 --trainer.max_epochs $Epochs --trainer.precision 16-mixed \
    --trainer.accelerator gpu --trainer.devices 1 --ckpt_path /work/$rel 2>&1 | tee -a /work/train.log"
"resumed $(Get-Date) from $rel" | Out-File (Join-Path $here 'run_tts.log') -Append
