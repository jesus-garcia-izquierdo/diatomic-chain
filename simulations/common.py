"""Shared helpers of the simulation scripts: paths, reference chain, results file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                       # run without installing the package

from diatomic_chain import ChainParameters          # noqa: E402
from diatomic_chain.plotting import use_style       # noqa: E402

FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Reference chain of the whole project (reduced units, hbar = k_B = 1).
REF = ChainParameters.textbook(mass_ratio=2.0)      # m1 = 1, m2 = 2, K1 = K2 = 1, a = 1

use_style()


def report(name: str, values: dict) -> None:
    """Store the numbers of one simulation in results/<name>.json and print them.

    One JSON file per script: every number quoted in the notes can be traced
    back to the script that computed it.
    """
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(values, indent=2, default=float, ensure_ascii=False)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(f"[{name}]\n{text}")
