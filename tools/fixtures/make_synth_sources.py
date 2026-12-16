"""Dev-time only: write synthetic "source" tracks for make_fixtures.py, so the test fixtures contain no real music.

Usage: python make_synth_sources.py <out_dir>

Seven 30 s pieces with music-like structure (chords, melody, drums, noise), at the sample rates, channel counts and
sample formats real files come in. make_fixtures.py takes a 10 s clip from each, exactly as it would from a library file.
"""
import os
import sys

import numpy as np
import soundfile as sf

DUR = 30.0


def note(t, f, harmonics=(1.0, 0.5, 0.25, 0.12), decay=2.0):
    y = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(harmonics))
    return y * np.exp(-decay * t)


def place(buf, sr, start, sig):
    i = int(start * sr)
    n = min(len(sig), len(buf) - i)
    if n > 0:
        buf[i:i + n] += sig[:n]


def kick(sr):
    t = np.arange(int(0.4 * sr)) / sr
    return np.sin(2 * np.pi * (50 + 100 * np.exp(-30 * t)) * t) * np.exp(-8 * t)


def snare(sr, rng):
    t = np.arange(int(0.25 * sr)) / sr
    return (0.6 * rng.standard_normal(len(t)) + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-18 * t)


def hat(sr, rng):
    t = np.arange(int(0.06 * sr)) / sr
    x = rng.standard_normal(len(t))
    return np.diff(x, prepend=0) * np.exp(-60 * t) * 0.5


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def piece(kind, sr, rng):
    n = int(DUR * sr)
    y = np.zeros(n)
    t1 = lambda d: np.arange(int(d * sr)) / sr  # noqa: E731
    if kind == "piano":  # slow arpeggiated chords
        prog = [[60, 64, 67, 72], [57, 60, 64, 69], [53, 57, 60, 65], [55, 59, 62, 67]]
        for b in range(int(DUR / 0.5)):
            ch = prog[(b // 4) % 4]
            place(y, sr, b * 0.5, 0.25 * note(t1(2.5), midi(ch[b % 4]), decay=1.5))
    elif kind == "rock":  # drums + distorted power chords
        beat = 60 / 120
        for b in range(int(DUR / beat)):
            place(y, sr, b * beat, 0.8 * (kick(sr) if b % 2 == 0 else snare(sr, rng)))
            place(y, sr, b * beat, hat(sr, rng)); place(y, sr, b * beat + beat / 2, hat(sr, rng))
        for b in range(int(DUR / (4 * beat))):
            root = midi([40, 43, 45, 38][b % 4])
            s = note(t1(4 * beat), root, harmonics=(1, 1, 0.8, 0.6, 0.5, 0.4), decay=0.3)
            place(y, sr, b * 4 * beat, 0.5 * np.tanh(3 * s))
    elif kind == "techno":  # four on the floor, acid bass line
        beat = 60 / 128
        for b in range(int(DUR / beat)):
            place(y, sr, b * beat, kick(sr)); place(y, sr, b * beat + beat / 2, 0.7 * hat(sr, rng))
            for k, m in enumerate([36, 36, 48, 39]):
                tt = t1(beat / 4)
                saw = 2 * ((midi(m) * tt) % 1) - 1
                place(y, sr, b * beat + k * beat / 4, 0.25 * saw * np.exp(-6 * tt))
    elif kind == "strings":  # sustained pad with vibrato and swells
        for i, ch in enumerate([[48, 55, 64, 72], [45, 52, 60, 69], [41, 48, 57, 65]]):
            tt = t1(DUR / 3 + 1)
            env = np.sin(np.pi * np.clip(tt / (DUR / 3 + 1), 0, 1)) ** 2
            s = sum(sum(a * np.sin(2 * np.pi * midi(m) * (k + 1) * tt + 0.004 * k * np.sin(2 * np.pi * 5.5 * tt) * midi(m))
                        for k, a in enumerate((1, 0.6, 0.4, 0.3, 0.2))) for m in ch)
            place(y, sr, i * DUR / 3, 0.05 * env * s)
    elif kind == "voice":  # vowel-like formant melody
        for i, m in enumerate([57, 60, 62, 64, 62, 60, 57, 55] * 4):
            tt = t1(0.9)
            f0 = midi(m) * (1 + 0.01 * np.sin(2 * np.pi * 5 * tt))
            src = sum(np.sin(2 * np.pi * f0 * k * tt) / k for k in range(1, 25))
            env = np.minimum(1, tt * 20) * np.exp(-1.2 * tt)
            place(y, sr, i * 0.9, 0.15 * env * src)
    elif kind == "ambient":  # filtered noise drone with slow beating
        tt = np.arange(n) / sr
        drone = sum(np.sin(2 * np.pi * f * tt) for f in (55, 55.4, 82.5, 110.3))
        noise = np.convolve(rng.standard_normal(n), np.ones(64) / 64, mode="same")
        y += 0.15 * drone * (0.6 + 0.4 * np.sin(2 * np.pi * 0.05 * tt)) + 0.3 * noise
    elif kind == "jazz":  # walking bass, ride cymbal, comping chords
        beat = 60 / 150
        walk = [36, 40, 43, 45, 41, 45, 48, 50, 43, 47, 50, 52, 36, 43, 40, 38]
        for b in range(int(DUR / beat)):
            place(y, sr, b * beat, 0.35 * note(t1(beat), midi(walk[b % 16]), decay=3))
            place(y, sr, b * beat, 0.4 * hat(sr, rng))
            if b % 4 in (1, 3):
                place(y, sr, b * beat + beat * 2 / 3, 0.4 * hat(sr, rng))
            if b % 4 == 1:
                for m in [64, 67, 71, 74]:
                    place(y, sr, b * beat + 0.1, 0.06 * note(t1(0.6), midi(m), decay=4))
    return y / (np.max(np.abs(y)) + 1e-9) * 0.7


FORMATS = [  # kind, rate, channels, subtype
    ("piano", 44100, 2, "PCM_16"),
    ("rock", 48000, 2, "PCM_24"),
    ("techno", 44100, 2, "PCM_16"),
    ("strings", 96000, 2, "FLOAT"),
    ("voice", 44100, 1, "PCM_16"),  # at 22.05 kHz the empty top band differs between soxr and r8brain (cos 0.998)
    ("ambient", 32000, 1, "FLOAT"),
    ("jazz", 88200, 2, "PCM_24"),
]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(42)
    for i, (kind, sr, ch, sub) in enumerate(FORMATS):
        y = piece(kind, sr, rng)
        if ch == 2:  # slight stereo spread so the downmix matters
            d = int(0.0007 * sr)
            y = np.stack([y, np.concatenate([np.zeros(d), y[:-d]]) * 0.9], axis=1)
        p = os.path.join(out, "%02d_%s.wav" % (i, kind))
        sf.write(p, y.astype(np.float32), sr, subtype=sub)
        print(p, sr, ch, sub)


if __name__ == "__main__":
    main()
