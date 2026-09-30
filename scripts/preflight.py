from __future__ import annotations
import json, platform, sys

def main() -> int:
    import torch
    info = {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu": props.name,
            "vram_gib": round(props.total_memory / 1024**3, 2),
            "cuda_runtime": torch.version.cuda,
        })
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if sys.version_info[:2] != (3, 12):
        print("WARNING: Isaac Lab 3.0 EA expects Python 3.12.")
    if not torch.cuda.is_available():
        print("FAIL: CUDA GPU is not visible. Do not silently switch simulator/backend.")
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
