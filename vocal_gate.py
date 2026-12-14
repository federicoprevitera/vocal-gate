"""vocal-gate: measure a vocal inside a mix before a person listens to it.

Usage: python vocal_gate.py mix.wav vocal_stem.wav [--min-db -8] [--max-db -4]
Needs: Python 3.9+, numpy, ffmpeg on the PATH (or pass --ffmpeg).
Exit code: 0 = pass, 1 = needs attention, 2 = could not measure.
"""
import argparse
import json
import subprocess
import sys

import numpy as np

SR = 16000


def load(path, ffmpeg, highpass=None):
    cmd = [ffmpeg, "-loglevel", "error", "-i", path]
    if highpass:
        cmd += ["-af", f"highpass=f={highpass}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    run = subprocess.run(cmd, capture_output=True)
    if run.returncode != 0 or not run.stdout:
        raise RuntimeError(f"ffmpeg could not read {path}")
    return np.frombuffer(run.stdout, dtype=np.float32).astype(float)


def vocal_in_mix(mix, vocal, max_shift=0.5):
    """Find the stem in the mix: correlation, time offset, level against the mix."""
    n = min(len(mix), len(vocal))
    mix, vocal = mix[:n], vocal[:n]
    e_mix, e_vocal = np.dot(mix, mix), np.dot(vocal, vocal)
    if e_mix < 1e-9 or e_vocal < 1e-9:
        raise RuntimeError("the mix or the vocal stem is silent")
    c = np.fft.irfft(np.fft.rfft(mix, 2 * n) * np.conj(np.fft.rfft(vocal, 2 * n)))
    k = min(int(max_shift * SR), n - 1)
    c = np.concatenate([c[-k:], c[: k + 1]])
    i = int(np.argmax(np.abs(c)))
    corr = c[i] / np.sqrt(e_mix * e_vocal)
    gain = abs(c[i]) / e_vocal
    level = 20 * np.log10(gain * np.sqrt(e_vocal / e_mix) + 1e-12)
    return float(corr), 1000 * (i - k) / SR, float(level)


def check(mix_path, vocal_path, ffmpeg="ffmpeg", min_db=-8.0, max_db=-4.0):
    # Above 200 Hz, so the kick and the bass do not hide the voice.
    corr, offset, level = vocal_in_mix(load(mix_path, ffmpeg, 200), load(vocal_path, ffmpeg, 200))
    peak = float(np.max(np.abs(load(mix_path, ffmpeg))))
    problems = []
    if abs(corr) < 0.1:
        problems.append("vocal not found in the mix")
    else:
        if level < min_db:
            problems.append("vocal too low")
        if level > max_db:
            problems.append("vocal too loud")
        if abs(offset) > 30:
            problems.append("vocal out of time")
    if peak >= 0.999:
        problems.append("possible clipping")
    return {"correlation": round(corr, 2), "offset_ms": round(offset, 1),
            "vocal_db_vs_mix": round(level, 1), "peak": round(peak, 3),
            "problems": problems, "pass": not problems}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check that a vocal is really in the mix, at the right level.")
    p.add_argument("mix")
    p.add_argument("vocal")
    p.add_argument("--min-db", type=float, default=-8.0)
    p.add_argument("--max-db", type=float, default=-4.0)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    try:
        result = check(a.mix, a.vocal, a.ffmpeg, a.min_db, a.max_db)
    except (RuntimeError, OSError) as e:
        print(json.dumps({"error": str(e), "pass": False}))
        sys.exit(2)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["pass"] else 1)