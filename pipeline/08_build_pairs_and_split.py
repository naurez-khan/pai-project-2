"""Stage 8: Build leakage-free train/test solution pairs. See docs/DESIGN.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2 import build_pairs_and_split

if __name__ == "__main__":
    build_pairs_and_split()
