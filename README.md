# vocal-gate

A small check that runs before a person listens to a mix. It answers four questions:

- Is the vocal really in the mix, or did the export lose it?
- Is it at the agreed level?
- Is it in time?
- Is the mix clipping?

```
python vocal_gate.py mix.wav vocal_stem.wav
```

It prints the measurements as JSON and exits with 0 (pass), 1 (needs attention) or 2 (could not measure). It needs Python, numpy and ffmpeg. `test_vocal_gate.py` runs six synthetic cases with a known answer.

## Why it exists

In my music project, finished songs sometimes arrived with a vocal that was missing, too low or late. Listening to everything catches that, but it wastes the listener on errors a machine can find. Now the machine looks first, and people listen for what it cannot judge.

## What it does not do

It does not tell you whether a voice sounds natural, whether the words are right or whether the performance is any good. That still needs ears. The default levels (-8 to -4 dB against the mix, above 200 Hz) are the ones we use for our songs, not a standard.

## Who made it

I defined the problem, the limits and the tests. AI agents wrote the code under my direction.