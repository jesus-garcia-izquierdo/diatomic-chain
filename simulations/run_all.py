#!/usr/bin/env python3
"""Run the ten simulations in order. Arguments (e.g. --quick) are passed on."""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in sorted(HERE.glob("[01][0-9]_*.py")):
    start = time.perf_counter()
    # one process per script: a failure is located at once and memory is released
    subprocess.run([sys.executable, script, *sys.argv[1:]], check=True, stdout=subprocess.DEVNULL)
    print(f"{script.name:32s} {time.perf_counter() - start:6.1f} s", flush=True)
