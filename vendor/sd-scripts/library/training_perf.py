"""Share the trainer adapter without adding the Anima library to MOSS sys.path."""
import runpy
from pathlib import Path

perf = runpy.run_path(str(Path(__file__).resolve().parents[3] / "library/training_perf.py"))["perf"]
