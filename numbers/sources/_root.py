"""Data root of the number scripts: the folder that holds studies/<study>/... result files.
Default: <repo>/results (the processed results in this repository). Set ISEMU_DATA_ROOT=<repo> after rerunning studies
in place (their outputs are written under studies/<study>/)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('ISEMU_DATA_ROOT', Path(__file__).resolve().parents[2] / 'results')).resolve()
