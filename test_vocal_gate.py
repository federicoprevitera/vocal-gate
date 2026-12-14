"""Synthetic cases with a known answer. Run: python test_vocal_gate.py [ffmpeg path]"""
import os
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vocal_gate import SR, check

FF = sys.argv[1] if len(sys.argv) > 1 else "ffmpeg"
rng = np.random.default_rng(1)
t = np.arange(SR * 8) / SR
vocal = np.sin(2 * np.pi * (300 + 40 * np.sin(2 * np.pi * 0.7 * t)) * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
vocal *= 0.1 / np.sqrt(np.mean(vocal ** 2))
band = rng.normal(0, 0.1, len(t))


def save(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


late = np.concatenate([np.zeros(int(0.1 * SR)), vocal])[: len(t)]
cases = {  # name: (mix, expected problem or None)
    "good": (band + 0.6 * vocal, None),
    "missing": (band, "vocal not found in the mix"),
    "too low": (band + 0.25 * vocal, "vocal too low"),
    "too loud": (0.3 * band + vocal, "vocal too loud"),
    "late 100 ms": (band + 0.6 * late, "vocal out of time"),
    "clipping": (4 * (band + 0.6 * vocal), "possible clipping"),
}
failed = 0
with tempfile.TemporaryDirectory() as d:
    v = os.path.join(d, "vocal.wav")
    save(v, vocal)
    for name, (mix, want) in cases.items():
        m = os.path.join(d, "mix.wav")
        save(m, mix)
        r = check(m, v, FF)
        ok = r["problems"] == ([want] if want else [])
        failed += not ok
        print("ok  " if ok else "FAIL", name, r)
sys.exit(1 if failed else 0)