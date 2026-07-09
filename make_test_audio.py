#!/usr/bin/env python3
"""Generate synthetic test fixtures: one compliant file + several spec violations."""
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pathlib import Path

OUT = Path("test_audio")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)


def speech_like(sr, dur, f0=140.0):
    """Crude speech-like signal: pulsed harmonics + shaped noise, with pauses."""
    t = np.arange(int(sr * dur)) / sr
    sig = sum((1.0 / (k + 1)) * np.sin(2 * np.pi * f0 * (k + 1) * t
              + 0.3 * np.sin(2 * np.pi * 3.1 * t)) for k in range(6))
    sig += 0.05 * rng.standard_normal(len(t))
    env = 0.5 * (1 + np.sign(np.sin(2 * np.pi * 1.7 * t)))  # syllabic gating
    env = np.convolve(env, np.ones(int(sr * 0.02)) / int(sr * 0.02), "same")
    sig *= env
    fade = int(sr * 0.02)
    sig[:fade] *= np.linspace(0, 1, fade)
    sig[-fade:] *= np.linspace(1, 0, fade)
    return sig


def normalize_lufs(y, sr, target):
    meter = pyln.Meter(sr)
    return y * 10 ** ((target - meter.integrated_loudness(y)) / 20)


SR = 48000

# 1. Compliant file
y = normalize_lufs(speech_like(SR, 5.0), SR, -23.0)
y += 10 ** (-70 / 20) * rng.standard_normal(len(y))  # very low noise bed
sf.write(OUT / "good_take.wav", y, SR, subtype="PCM_24")

# 2. Too loud + clipped
y = normalize_lufs(speech_like(SR, 4.0, 180), SR, -14.0)
y = np.clip(y * 3.0, -1.0, 1.0)
sf.write(OUT / "clipped_loud.wav", y, SR, subtype="PCM_24")

# 3. Wrong sample rate + wrong bit depth
y = normalize_lufs(speech_like(44100, 4.0, 120), 44100, -23.0)
sf.write(OUT / "wrong_format.wav", y, 44100, subtype="PCM_16")

# 4. Noisy room tone (bad noise floor) + long lead silence
y = speech_like(SR, 4.0, 150)
lead = np.zeros(int(SR * 1.5))
y = np.concatenate([lead, y])
y = normalize_lufs(y, SR, -23.0)
y += 10 ** (-42 / 20) * rng.standard_normal(len(y))  # hissy floor
sf.write(OUT / "noisy_room.wav", y, SR, subtype="PCM_24")

# 5. Stereo instead of mono, with DC offset
y = normalize_lufs(speech_like(SR, 4.0, 160), SR, -23.0)
st = np.stack([y, y * 0.9], axis=1) + 0.01
sf.write(OUT / "stereo_dc.wav", st, SR, subtype="PCM_24")

print("Test fixtures written to", OUT)
