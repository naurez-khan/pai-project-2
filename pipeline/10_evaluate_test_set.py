"""Stage 10: Held-out test set evaluation and reporting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2 import evaluate_test_set

if __name__ == "__main__":
    evaluate_test_set()
