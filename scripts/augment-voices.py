"""Generate private voice variants after extract-starter-features.ts and before training.

Requires praat-parselmouth 0.4.7, NumPy and SciPy. Only features are retained.
Run from the project root with the bundled extractor in dataset/.extract-starter.cjs.
"""

import base64
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from typing import NamedTuple
import warnings

import numpy as np
import parselmouth as pm
from parselmouth.praat import call, run
from scipy.signal import butter, sosfilt


class Voice(NamedTuple):
    semitones: float
    formants: float
    duration: float
    effects: bool = False


# Vary pitch, vowel resonance and speed independently, including opposite shifts.
VOICES = [
    Voice(-5, 0.85, 1.10), Voice(5, 1.15, 0.90),
    Voice(-3, 1.02, 0.80), Voice(3, 0.98, 1.20),
    Voice(-1, 0.88, 0.95), Voice(1, 1.12, 1.05),
    Voice(-4, 0.93, 1.15, effects=True), Voice(4, 1.07, 0.85, effects=True),
    Voice(-2, 1.06, 0.92, effects=True), Voice(2, 0.94, 1.08, effects=True),
]
# Separate settings for evaluation. The first four test voices alone, the last
# two also test room reflections, microphone coloration and background noise.
PROBES = [
    Voice(-4.5, 0.89, 0.86), Voice(4.5, 1.11, 1.14),
    Voice(-2.5, 1.09, 1.07), Voice(2.5, 0.91, 0.93),
    Voice(-3.5, 0.90, 1.12, effects=True), Voice(3.5, 1.10, 0.88, effects=True),
]


def microphone_effects(samples, rate, rng):
    low = sosfilt(butter(1, 1200, fs=rate, output="sos"), samples)
    colored = samples + (10 ** (rng.uniform(-6, 6) / 20) - 1) * low
    room = colored.copy()
    for delay_ms, gain in [(13, 0.12), (29, -0.08), (47, 0.05), (71, -0.03)]:
        delay = round(rate * (delay_ms + rng.uniform(-4, 4)) / 1000)
        room[delay:] += gain * colored[:-delay]
    rms = np.sqrt(np.mean(room ** 2))
    noise = rng.normal(0, rms * 10 ** (-rng.uniform(15, 35) / 20), len(room))
    return room + noise


def render(sound, pitch, profile, seed):
    # Praat also uses randomness for overlap-add in unvoiced regions.
    run(f"random_initializeWithSeedUnsafelyButPredictably ({seed})")
    with warnings.catch_warnings():
        # A whispered consonant has no F0 to shift. Praat still modifies the
        # resonance and duration without inventing a voiced component.
        warnings.filterwarnings("ignore", message="Pitch has not been changed because the sound was entirely voiceless")
        changed = call([sound, pitch], "Change speaker", profile.formants,
                       2 ** (profile.semitones / 12), 1.0, profile.duration)
    samples = changed.values[0]
    rate = sound.sampling_frequency
    if changed.sampling_frequency != rate or abs(len(samples) - sound.n_samples * profile.duration) > 3:
        raise ValueError("Unexpected sample rate or duration after voice transformation.")
    if profile.effects:
        samples = microphone_effects(samples, rate, np.random.default_rng(seed))
    peak = np.max(np.abs(samples))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Voice transformation produced empty or non-finite audio.")
    return (samples / peak).astype("<f4")


def augment_batch(rows):
    with subprocess.Popen(
        ["node", "dataset/.extract-starter.cjs", "--variants"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as extractor:
        for row in rows:
            path = Path("dataset/normalized") / (row["id"] + ".wav")
            sound = pm.Sound(str(path))
            pitch = sound.to_pitch(pitch_floor=65, pitch_ceiling=550)
            profiles = VOICES + (PROBES if row["reviewed"] else [])
            audio = []
            for index, profile in enumerate(profiles):
                key = f"{row['id']}:{index}".encode()
                seed = int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "big") or 1
                samples = render(sound, pitch, profile, seed)
                audio.append(base64.b64encode(samples.tobytes()).decode("ascii"))
            request = {"sampleRate": sound.sampling_frequency, "audio": audio}
            extractor.stdin.write(json.dumps(request) + "\n")
            extractor.stdin.flush()
            features = json.loads(extractor.stdout.readline())
            if len(features) != len(profiles):
                raise ValueError("Incomplete feature batch.")
            # Keep derivatives nested under their source so every split is made
            # on original takes before any synthetic training rows are added.
            row["voices"] = features[:len(VOICES)]
            row["probes"] = features[len(VOICES):]
        extractor.stdin.close()
        if extractor.wait() != 0:
            raise RuntimeError("Feature extraction failed.")
    return rows


def main():
    path = Path("dataset/.starter-features.json")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct original recordings.")
    batches = [rows[start:start + 64] for start in range(0, len(rows), 64)]
    augmented = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(augment_batch, batches):
            augmented.extend(batch)
            print(f"Processed {len(augmented)}/{len(rows)} clips.", flush=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(augmented, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)
    count = sum(len(row["voices"]) for row in augmented if row["training"])
    print(f"Generated {count} training variants. Test probes are reserved for evaluation.")


if __name__ == "__main__":
    main()
