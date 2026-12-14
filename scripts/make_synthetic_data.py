"""Generate synthetic LOBSTER-format days into data/synth/ (stand-in for real data)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from src import synth_market as sm

DATES = ["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/synth"
    rng = np.random.default_rng(7)
    for k, d in enumerate(DATES):
        t = time.time()
        scale = float(np.exp(0.12 * rng.standard_normal()))      # day-to-day activity level
        stem, n = sm.write_day(out, "SYN", d, seed=100 + k, day_scale=scale)
        print(stem, n, "rows", f"scale={scale:.2f}", f"{time.time()-t:.1f}s")
