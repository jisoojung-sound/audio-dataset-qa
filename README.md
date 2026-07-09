# Audio Dataset QA Toolkit

Batch technical QA for speech/voice audio datasets. Validates every file in a
delivery against a JSON spec and produces a per-file PASS/FAIL report — built
for the "consistency at scale" problem: one great recording is easy, ten
thousand spec-compliant ones are not.

Built by an audio post-production engineer (18+ yrs film/OTT dialogue, ADR,
Foley, mastering) as delivery-gate tooling for multilingual dubbing and
speech-data work.

## What it checks

| Category | Metric | Method |
|---|---|---|
| Format | Sample rate, bit depth, channels, duration | `soundfile` header inspection |
| Loudness | Integrated LUFS vs. target ± tolerance | ITU-R BS.1770 (`pyloudnorm`) |
| Peaks | True peak (dBTP) | 4x oversampling (`librosa` soxr resample) |
| Clipping | Runs of consecutive full-scale samples | sample-level scan |
| Noise floor | 10th-percentile frame RMS (dBFS) | `librosa.feature.rms` |
| Silence | Leading / trailing silence duration | RMS gate at -50 dBFS |
| DC offset | Mean sample offset | sample mean |

Every threshold lives in the spec file, not the code — the same script
enforces a 48k/24-bit/-23 LUFS OTT-style spec today and a 16k mono ASR spec
tomorrow.

## Usage

```bash
pip install librosa soundfile pyloudnorm numpy

python audio_qa.py ./delivery_batch --spec spec_speech_dataset.json --report qa_report.csv
```

Exit code is `0` only if every file passes, so it drops straight into CI or a
pre-delivery gate:

```bash
python audio_qa.py ./batch --spec spec.json && ./upload_to_client.sh
```

## Example output

```
FILE                         STATUS      SR  BIT  CH    LUFS   dBTP   NOISE
--------------------------------------------------------------------------
clipped_loud.wav             FAIL     48000   24   1    -6.3    0.5    -9.9
    !! LUFS -6.3 outside -23.0±1.0
    !! true peak 0.5 dBTP > max -2.0
    !! clipping detected (1875 run(s))
good_take.wav                PASS     48000   24   1   -23.0  -11.4   -70.1
wrong_format.wav             FAIL     44100   16   1   -23.0  -11.3   -27.6
    !! sample_rate 44100 != 48000
    !! bit_depth 16 != 24

1/5 passed. Report: qa_report.csv
```

A full machine-readable CSV (`qa_report.csv`) is written alongside, with every
measured value per file — useful for trend analysis across vendors or
recording sites.

## Spec file

```json
{
  "sample_rate": 48000,
  "bit_depth": 24,
  "channels": 1,
  "min_duration_s": 1.0,
  "max_duration_s": 30.0,
  "lufs_target": -23.0,
  "lufs_tolerance": 1.0,
  "max_true_peak_dbtp": -2.0,
  "no_clipping": true,
  "max_noise_floor_dbfs": -55.0,
  "max_lead_silence_s": 0.5,
  "max_tail_silence_s": 1.0,
  "max_dc_offset": 0.002
}
```

Omit any key to skip that check.

## Test fixtures

`make_test_audio.py` generates five synthetic speech-like files — one
compliant, four with deliberate violations (clipping, wrong format, bad noise
floor, stereo + DC offset) — so the validator can be demonstrated end-to-end
without any real recordings.

```bash
python make_test_audio.py
python audio_qa.py test_audio --spec spec_speech_dataset.json
```

## Design notes

- **Measurement and policy are separated.** `measure_file()` computes
  everything; `validate()` compares against the spec. Adding a new client spec
  is a JSON file, not a code change.
- **True peak** uses 4x oversampling per BS.1770-4 practice rather than raw
  sample peak, which understates inter-sample overs.
- **Noise floor** is estimated as the 10th percentile of frame RMS — a robust
  proxy for room tone/hiss between speech, without needing a VAD.
- **Failures don't stop the batch.** Unreadable files are reported as ERROR
  rows and the run continues.

## Roadmap

- SNR estimate using energy-based VAD segmentation
- Per-batch summary statistics (LUFS distribution, vendor comparison)
- Optional auto-remediation pass (loudness normalize + peak limit via ffmpeg)

## License

MIT
