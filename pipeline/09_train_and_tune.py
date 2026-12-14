"""Stage 9: Cross-validated hyperparameter tuning of the scikit-learn Pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2 import train_and_tune

if __name__ == "__main__":
    train_and_tune()
