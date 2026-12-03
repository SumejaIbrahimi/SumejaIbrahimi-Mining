"""Paths shared by the command-line tools and their tests."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CANDIDATES_PATH = REPO_ROOT / "data/spoc/mining/candidates.txt"
