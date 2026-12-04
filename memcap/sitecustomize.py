# (Nov 2026) Keep the TTS run inside the 2060's 6 GB. Without a cap, PyTorch's cache grows to ~5.9 GB and WSL
# spills the rest into system RAM, which drops training from ~1.7 to ~0.4 it/s. With a cap the allocator frees
# its cache and retries before going over. Loaded via PYTHONPATH=/work/memcap; MEMCAP_FRACTION overrides.
import os
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMCAP_FRACTION", "0.8")), 0)
except Exception as e:
    print("memcap skipped:", e)
