"""Run delivery_workflow.py with a terrain variant selected (2026-10-19, terrain v8 pre-validation).

The Detach launcher does not pass the caller's environment, so this wrapper sets LOADSHIFT_TERRAIN_VARIANT before any project module is
imported and then runs the workflow with the remaining arguments: python scripts/run_terrain_variant.py v8 continue --run ... ."""
import os
import runpy
import sys
from pathlib import Path

variant = sys.argv[1]
os.environ["LOADSHIFT_TERRAIN_VARIANT"] = variant
script = Path(__file__).with_name("delivery_workflow.py")
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
