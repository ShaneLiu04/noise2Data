"""Self-designed experiments for Stanford CME 296 lectures 5-8 (the course has no homework).

Builds on the 6.S184 Lab 2 (2D flow matching) and Lab 3 (MNIST DiT) code instead of re-implementing it.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB2 = ROOT.parent / "iap2026" / "lab2-flow-score"
LAB3 = ROOT.parent / "iap2026" / "lab3-dit-vae"
for _p in (LAB2, LAB3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
