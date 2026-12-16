"""Dev-time only: export a Hugging Face CLAP checkpoint to two ONNX files.

    audio_encoder.onnx  input_features [B,1,1001,64] float32 -> audio_embeds [B,512] (not normalised)
    text_encoder.onnx   input_ids [B,T] int64, attention_mask [B,T] int64 -> text_embeds [B,512] (not normalised)

Usage: python export_clap.py <hf_model_dir> <out_dir> [--opset 17]
"""
import argparse
import os
import shutil

import numpy as np
import onnxruntime as ort
import torch
from transformers import ClapAudioModelWithProjection, ClapTextModelWithProjection


class AudioWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_features):
        return self.m(input_features=input_features).audio_embeds


class TextWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).text_embeds


def export(model, args, names, out_names, axes, path, opset):
    torch.onnx.export(model, args, path, input_names=names, output_names=out_names,
                      dynamic_axes=axes, opset_version=opset, do_constant_folding=True, dynamo=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    audio = ClapAudioModelWithProjection.from_pretrained(a.src).eval()
    print("audio enable_fusion =", audio.config.enable_fusion)
    text = ClapTextModelWithProjection.from_pretrained(a.src).eval()

    torch.manual_seed(0)
    x = torch.randn(2, 1, 1001, 64) * 20 - 40
    ids = torch.tensor([[0, 713, 16, 10, 2335, 2, 1, 1], [0, 2335, 2, 1, 1, 1, 1, 1]])
    mask = (ids != 1).long()
    mask[:, 0] = 1

    ap_path = os.path.join(a.out, "audio_encoder.onnx")
    tp_path = os.path.join(a.out, "text_encoder.onnx")
    with torch.no_grad():
        # References first: tracing leaves the eager modules in a state that gives different outputs.
        ref_a = AudioWrap(audio)(x).numpy()
        ref_t = TextWrap(text)(ids, mask).numpy()
        export(AudioWrap(audio), (x,), ["input_features"], ["audio_embeds"],
               {"input_features": {0: "batch"}, "audio_embeds": {0: "batch"}}, ap_path, a.opset)
        export(TextWrap(text), (ids, mask), ["input_ids", "attention_mask"], ["text_embeds"],
               {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                "text_embeds": {0: "batch"}}, tp_path, a.opset)

    for p, feeds, ref in [(ap_path, {"input_features": x.numpy()}, ref_a),
                          (tp_path, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}, ref_t)]:
        s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        print(os.path.basename(p), f"{os.path.getsize(p) / 1e6:.0f} MB")
        for i in s.get_inputs():
            print("  in ", i.name, i.shape, i.type)
        for o in s.get_outputs():
            print("  out", o.name, o.shape, o.type)
        y = s.run(None, feeds)[0]
        cos = (y * ref).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(ref, axis=1)
        print("  ORT vs torch: max abs diff %.2e, min cosine %.7f" % (np.abs(y - ref).max(), cos.min()))

    for f in ["vocab.json", "merges.txt", "preprocessor_config.json", "tokenizer_config.json",
              "special_tokens_map.json", "config.json"]:
        shutil.copy(os.path.join(a.src, f), a.out)


if __name__ == "__main__":
    main()
