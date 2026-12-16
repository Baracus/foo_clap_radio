"""Dev-time only: make the golden test fixtures for the C++ front end, tokenizer and encoders.

Usage: python make_fixtures.py <hf_model_dir> <out_dir> <source1> ... <source7>

For each source file (make_synth_sources.py writes shareable synthetic ones), a 10 s clip at 40% of the track is written twice:
  clipNN_src.wav  the original samples (native rate, all channels, 16-bit PCM or float) plus 0.5 s margin either side,
                  for the end-to-end test (downmix + resample + front end + encoder; tolerance-based)
  clipNN.wav      mono float32 at 48 kHz, exactly 480000 samples, made from the _src clip with soxr VHQ,
                  for the exact front-end test
Three synthetic clips are added: a 3.2 s clip (exercises repeatpad), digital silence, and a log sine sweep.

Reference outputs (raw little-endian float32 / int64, shapes in manifest.json):
  clipNN.mel.f32  [1001, 64]  ClapFeatureExtractor output for clipNN.wav
  clipNN.emb.f32  [512]       audio_embeds from the PyTorch model (not normalised)
  prompts: token ids (int64) and text_embeds [512] per prompt
The source files are only read.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import ClapAudioModelWithProjection, ClapFeatureExtractor, ClapTextModelWithProjection, RobertaTokenizer

PROMPTS = [
    "jazz",
    "Calm piano music for a rainy evening",
    "aggressive heavy metal with distorted guitars and double bass drums",
    "upbeat 80s synth-pop",
    "lo-fi hip hop beats to study to",
    "a slow, sad song with a female singer",
    "Dutch folk songs",
    "music like Radiohead's OK Computer",
    "minimal techno at 128 BPM",
    "baroque harpsichord & strings",
    "Brazilian bossa nova with nylon guitar",
    "ambient drone, no drums",
    "café jazz — smooth saxophone",
    "Björk-style experimental electronic pop",
    "J-pop アニメ opening theme",
    "    extra   spaces\tand\ttabs   ",
    "UPPERCASE PUNK ROCK!!!",
    "don't stop me now, it's 1979",
    "reggae with heavy dub bass 🎶",
    "a very long description of a piece of orchestral film music with brass fanfares, soaring strings, choir, "
    "timpani rolls and a big emotional climax that builds slowly over several minutes before fading out quietly",
]


def write_raw(path, arr):
    np.ascontiguousarray(arr).tofile(path)


def main():
    src, out, sources = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    fe = ClapFeatureExtractor.from_pretrained(src)
    tok = RobertaTokenizer.from_pretrained(src)
    audio = ClapAudioModelWithProjection.from_pretrained(src).eval()
    text = ClapTextModelWithProjection.from_pretrained(src).eval()
    sr = fe.sampling_rate
    n = fe.nb_max_samples
    man = {"model": os.path.basename(os.path.normpath(src)), "sampling_rate": sr, "clips": [], "prompts": []}

    clips = []
    for i, p in enumerate(sources):
        info = sf.info(p)
        margin = 0.5
        start = max(0.0, info.duration * 0.4 - margin)
        f0 = int(start * info.samplerate)
        nf = int((10.0 + 2 * margin) * info.samplerate)
        x, rate = sf.read(p, start=f0, frames=nf, dtype="float32", always_2d=True)
        name = "clip%02d" % i
        sf.write(os.path.join(out, name + "_src.wav"), x, rate, subtype="FLOAT")
        mono = x.mean(axis=1, dtype=np.float64)
        y = soxr.resample(mono, rate, sr, quality="VHQ")
        off = int(round(margin * sr))
        y = y[off:off + n].astype(np.float32)
        assert len(y) == n, len(y)
        clips.append((name, y, {"source_rate": rate, "source_channels": x.shape[1],
                                "src_offset_s": margin, "origin": "source: " + os.path.basename(p)}))

    t = np.arange(n) / sr
    rng = np.random.default_rng(1234)
    short = (0.3 * np.sin(2 * np.pi * 220 * t[:153600]) + 0.05 * rng.standard_normal(153600)).astype(np.float32)
    sweep = (0.5 * np.sin(2 * np.pi * 30 * 10 / np.log(16000 / 30) * (np.exp(t / 10 * np.log(16000 / 30)) - 1))).astype(np.float32)
    clips.append(("clip%02d" % len(clips), short, {"origin": "synthetic: 3.2 s tone + noise (repeatpad)"}))
    clips.append(("clip%02d" % len(clips), np.zeros(n, np.float32), {"origin": "synthetic: silence"}))
    clips.append(("clip%02d" % len(clips), sweep, {"origin": "synthetic: log sweep 30 Hz - 16 kHz"}))

    for name, y, meta in clips:
        sf.write(os.path.join(out, name + ".wav"), y, sr, subtype="FLOAT")
        y_rt, _ = sf.read(os.path.join(out, name + ".wav"), dtype="float32")
        assert np.array_equal(y_rt, y)
        feats = fe(y, sampling_rate=sr, return_tensors="np")["input_features"]  # [1,1,1001,64]
        mel = feats[0, 0].astype(np.float32)
        with torch.no_grad():
            emb = audio(input_features=torch.from_numpy(feats.astype(np.float32))).audio_embeds[0].numpy()
        write_raw(os.path.join(out, name + ".mel.f32"), mel)
        write_raw(os.path.join(out, name + ".emb.f32"), emb.astype(np.float32))
        man["clips"].append(dict(name=name, samples=len(y), mel_shape=list(mel.shape), emb_dim=len(emb), **meta))
        print(name, meta.get("origin"), "mel range %.1f..%.1f" % (mel.min(), mel.max()), flush=True)

    for i, ptxt in enumerate(PROMPTS):
        enc = tok(ptxt, return_tensors="pt", truncation=True, max_length=tok.model_max_length)
        with torch.no_grad():
            emb = text(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).text_embeds[0].numpy()
        ids = enc["input_ids"][0].numpy().astype(np.int64)
        name = "prompt%02d" % i
        write_raw(os.path.join(out, name + ".ids.i64"), ids)
        write_raw(os.path.join(out, name + ".emb.f32"), emb.astype(np.float32))
        man["prompts"].append({"name": name, "text": ptxt, "ids": ids.tolist(), "emb_dim": len(emb)})
    man["tokenizer_max_length"] = tok.model_max_length

    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print("prompts:", len(PROMPTS), "max tokens:", max(len(p["ids"]) for p in man["prompts"]))


if __name__ == "__main__":
    main()
