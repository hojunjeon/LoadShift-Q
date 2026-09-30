# Assets

NVIDIA/ANYbotics robot assets are not redistributed in this repository.

Generate the project composition locally:

```bash
python scripts/build_asset.py --source /absolute/path/to/anymal_c.usd
```

Expected output: `assets/generated/anymal_c_load.usda`.

The generated composition adds:
- collider tray fixed under the ANYmal base hierarchy
- rigid payload body
- one X-axis prismatic joint named `payload_slide`
- limits ±0.15 m

The joint is passive. The policy never commands it.
