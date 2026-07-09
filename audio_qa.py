#!/usr/bin/env python3
"""
audio_qa.py — Batch audio dataset QA validator for speech/voice collections.

Validates every audio file in a directory against a JSON technical spec:

  * Container / format : sample rate, bit depth, channel count, duration
  * Loudness           : integrated LUFS (ITU-R BS.1770 via pyloudnorm)
  * True peak          : 4x-oversampled peak estimate (dBTP)
  * Clipping           : runs of consecutive full-scale samples
  * Noise floor        : low-percentile frame RMS during non-speech (dBFS)
  * Silence padding    : leading / trailing silence duration
  * DC offset          : mean sample offset

Outputs a per-file PASS/FAIL table, a CSV report, and a non-zero exit code
if any file fails — so it drops straight into a CI or pre-delivery gate.

Usage:
    python audio_qa.py ./delivery_batch --spec spec_speech_dataset.json
    python audio_qa.py ./delivery_batch --spec spec.json --report qa_report.csv

Author: Jisoo Jung — Sound Fount Studio
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import pyloudnorm as pyln

AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}

# soundfile subtype -> nominal bit depth
SUBTYPE_BITDEPTH = {
    "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
    "FLOAT": 32, "DOUBLE": 64, "PCM_U8": 8, "PCM_S8": 8,
}


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

@dataclass
class FileMetrics:
    path: Path
    sample_rate: int = 0
    bit_depth: int | None = None
    channels: int = 0
    duration_s: float = 0.0
    lufs_integrated: float | None = None
    true_peak_dbtp: float | None = None
    clipped_runs: int = 0
    noise_floor_dbfs: float | None = None
    lead_silence_s: float = 0.0
    tail_silence_s: float = 0.0
    dc_offset: float = 0.0
    error: str | None = None
    failures: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.error is None and not self.failures


def measure_file(path: Path) -> FileMetrics:
    m = FileMetrics(path=path)
    try:
        info = sf.info(str(path))
        m.sample_rate = info.samplerate
        m.channels = info.channels
        m.duration_s = info.frames / info.samplerate
        m.bit_depth = SUBTYPE_BITDEPTH.get(info.subtype)

        # Load at native rate, keep channels for per-channel checks
        y, sr = sf.read(str(path), always_2d=True)  # (frames, ch), float64
        y = y.astype(np.float64)
        mono = y.mean(axis=1)

        m.dc_offset = float(np.mean(mono))

        # ---- Integrated loudness (BS.1770) ----
        if m.duration_s >= 0.5:
            meter = pyln.Meter(sr)  # block size 400 ms
            try:
                m.lufs_integrated = float(meter.integrated_loudness(y))
            except Exception:
                m.lufs_integrated = None

        # ---- True peak: 4x oversampling ----
        peak = 0.0
        for ch in range(y.shape[1]):
            up = librosa.resample(y[:, ch], orig_sr=sr, target_sr=sr * 4,
                                  res_type="soxr_hq")
            peak = max(peak, float(np.max(np.abs(up))))
        m.true_peak_dbtp = 20 * np.log10(peak) if peak > 0 else -np.inf

        # ---- Clipping: runs of >= 3 consecutive samples at full scale ----
        clip_mask = np.abs(y).max(axis=1) >= 0.999
        runs, run_len = 0, 0
        for c in clip_mask:
            run_len = run_len + 1 if c else 0
            if run_len == 3:  # count each run once, at length 3
                runs += 1
        m.clipped_runs = runs

        # ---- Noise floor: 10th percentile of frame RMS ----
        frame, hop = 2048, 512
        rms = librosa.feature.rms(y=mono, frame_length=frame, hop_length=hop)[0]
        rms = rms[rms > 0]
        if rms.size:
            m.noise_floor_dbfs = float(20 * np.log10(np.percentile(rms, 10)))

        # ---- Leading / trailing silence (threshold -50 dBFS RMS) ----
        thresh = 10 ** (-50 / 20)
        rms_all = librosa.feature.rms(y=mono, frame_length=frame,
                                      hop_length=hop)[0]
        active = np.where(rms_all > thresh)[0]
        if active.size:
            m.lead_silence_s = active[0] * hop / sr
            m.tail_silence_s = (len(rms_all) - 1 - active[-1]) * hop / sr
        else:
            m.lead_silence_s = m.tail_silence_s = m.duration_s

    except Exception as e:  # noqa: BLE001 — report, don't crash the batch
        m.error = f"{type(e).__name__}: {e}"
    return m


# --------------------------------------------------------------------------
# Spec validation
# --------------------------------------------------------------------------

def validate(m: FileMetrics, spec: dict) -> None:
    if m.error:
        return
    f = m.failures

    if "sample_rate" in spec and m.sample_rate != spec["sample_rate"]:
        f.append(f"sample_rate {m.sample_rate} != {spec['sample_rate']}")

    if "bit_depth" in spec and m.bit_depth != spec["bit_depth"]:
        f.append(f"bit_depth {m.bit_depth} != {spec['bit_depth']}")

    if "channels" in spec and m.channels != spec["channels"]:
        f.append(f"channels {m.channels} != {spec['channels']}")

    if "min_duration_s" in spec and m.duration_s < spec["min_duration_s"]:
        f.append(f"duration {m.duration_s:.2f}s < min {spec['min_duration_s']}s")
    if "max_duration_s" in spec and m.duration_s > spec["max_duration_s"]:
        f.append(f"duration {m.duration_s:.2f}s > max {spec['max_duration_s']}s")

    if m.lufs_integrated is not None and "lufs_target" in spec:
        tol = spec.get("lufs_tolerance", 1.0)
        if abs(m.lufs_integrated - spec["lufs_target"]) > tol:
            f.append(f"LUFS {m.lufs_integrated:.1f} outside "
                     f"{spec['lufs_target']}±{tol}")

    if m.true_peak_dbtp is not None and "max_true_peak_dbtp" in spec:
        if m.true_peak_dbtp > spec["max_true_peak_dbtp"]:
            f.append(f"true peak {m.true_peak_dbtp:.1f} dBTP > "
                     f"max {spec['max_true_peak_dbtp']}")

    if spec.get("no_clipping", True) and m.clipped_runs > 0:
        f.append(f"clipping detected ({m.clipped_runs} run(s))")

    if m.noise_floor_dbfs is not None and "max_noise_floor_dbfs" in spec:
        if m.noise_floor_dbfs > spec["max_noise_floor_dbfs"]:
            f.append(f"noise floor {m.noise_floor_dbfs:.1f} dBFS > "
                     f"max {spec['max_noise_floor_dbfs']}")

    if "max_lead_silence_s" in spec and m.lead_silence_s > spec["max_lead_silence_s"]:
        f.append(f"lead silence {m.lead_silence_s:.2f}s > "
                 f"max {spec['max_lead_silence_s']}s")
    if "max_tail_silence_s" in spec and m.tail_silence_s > spec["max_tail_silence_s"]:
        f.append(f"tail silence {m.tail_silence_s:.2f}s > "
                 f"max {spec['max_tail_silence_s']}s")

    if "max_dc_offset" in spec and abs(m.dc_offset) > spec["max_dc_offset"]:
        f.append(f"DC offset {m.dc_offset:+.4f} > max ±{spec['max_dc_offset']}")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

CSV_FIELDS = [
    "file", "status", "sample_rate", "bit_depth", "channels", "duration_s",
    "lufs_integrated", "true_peak_dbtp", "clipped_runs", "noise_floor_dbfs",
    "lead_silence_s", "tail_silence_s", "dc_offset", "failures",
]


def write_csv(results: list[FileMetrics], out: Path) -> None:
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for m in results:
            w.writerow({
                "file": m.path.name,
                "status": "ERROR" if m.error else ("PASS" if m.passed else "FAIL"),
                "sample_rate": m.sample_rate,
                "bit_depth": m.bit_depth,
                "channels": m.channels,
                "duration_s": f"{m.duration_s:.3f}",
                "lufs_integrated": "" if m.lufs_integrated is None else f"{m.lufs_integrated:.2f}",
                "true_peak_dbtp": "" if m.true_peak_dbtp is None else f"{m.true_peak_dbtp:.2f}",
                "clipped_runs": m.clipped_runs,
                "noise_floor_dbfs": "" if m.noise_floor_dbfs is None else f"{m.noise_floor_dbfs:.1f}",
                "lead_silence_s": f"{m.lead_silence_s:.2f}",
                "tail_silence_s": f"{m.tail_silence_s:.2f}",
                "dc_offset": f"{m.dc_offset:+.5f}",
                "failures": m.error or "; ".join(m.failures),
            })


def print_table(results: list[FileMetrics]) -> None:
    print(f"\n{'FILE':<28} {'STATUS':<7} {'SR':>6} {'BIT':>4} {'CH':>3} "
          f"{'LUFS':>7} {'dBTP':>6} {'NOISE':>7}")
    print("-" * 74)
    for m in results:
        status = "ERROR" if m.error else ("PASS" if m.passed else "FAIL")
        lufs = "-" if m.lufs_integrated is None else f"{m.lufs_integrated:.1f}"
        tp = "-" if m.true_peak_dbtp is None else f"{m.true_peak_dbtp:.1f}"
        nf = "-" if m.noise_floor_dbfs is None else f"{m.noise_floor_dbfs:.1f}"
        print(f"{m.path.name:<28} {status:<7} {m.sample_rate:>6} "
              f"{str(m.bit_depth):>4} {m.channels:>3} {lufs:>7} {tp:>6} {nf:>7}")
        for reason in ([m.error] if m.error else m.failures):
            print(f"    !! {reason}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Batch audio dataset QA validator")
    ap.add_argument("directory", type=Path, help="Directory of audio files")
    ap.add_argument("--spec", type=Path, required=True, help="JSON spec file")
    ap.add_argument("--report", type=Path, default=Path("qa_report.csv"))
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    files = sorted(p for p in args.directory.rglob("*")
                   if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        print(f"No audio files found in {args.directory}", file=sys.stderr)
        return 2

    print(f"Validating {len(files)} file(s) against {args.spec.name} ...")
    results = []
    for p in files:
        m = measure_file(p)
        validate(m, spec)
        results.append(m)

    print_table(results)
    write_csv(results, args.report)

    n_fail = sum(1 for m in results if not m.passed)
    print(f"\n{len(results) - n_fail}/{len(results)} passed. "
          f"Report: {args.report}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
