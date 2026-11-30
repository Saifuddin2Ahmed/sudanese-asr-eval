"""Re-decode only the anti-phase SDN-test clips with the fixed downmix (paper v2).

    python scripts/redecode_antiphase.py --system zs_turbo --zip Sudanese_dialect_speech_dataset.zip \
        --out results/v2_redecode [--ckpt DIR] [--control 20]

In v1 the loader averaged the two channels of every stereo clip. 58 SDN-test clips (all from
programme wb, episode 03) store the speech in anti-phase (r between -0.81 and -0.996), so the
average cancelled most of the speech. This script finds those clips from the audio itself
(experiments/data.is_antiphase), loads them with the fixed downmix ((L - R) / 2), decodes them
with the paper's protocol (greedy, Arabic token, max_new_tokens=225) and writes

    <out>/<system>__antiphase.jsonl   id, ref, hyp for the affected clips
    <out>/<system>__control.jsonl     id, ref, hyp, v1_hyp for --control unaffected clips

The control clips are NOT affected by the fix; re-decoding them measures how far this
re-decode (e.g. CPU fp32) drifts from the original Kaggle T4 fp16 run. splice_v2.py then
replaces the affected clips in results/hyps_sdn_test/ and leaves the other 311 unchanged.

Systems: zs_small, zs_medium, zs_large_v2, zs_large_v3, zs_turbo (Hub ids);
ft_small (--ckpt = the saved best_model dir of run_finetune.py);
lora_turbo (--ckpt = the saved LoRA adapter dir; base openai/whisper-large-v3-turbo).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402,F401  (import before librosa/soxr: avoids OpenMP runtime clashes on Windows)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import data  # noqa: E402

ZS = {"zs_small": ("openai/whisper-small", 16), "zs_medium": ("openai/whisper-medium", 16),
      "zs_large_v2": ("openai/whisper-large-v2", 8), "zs_large_v3": ("openai/whisper-large-v3", 8),
      "zs_turbo": ("openai/whisper-large-v3-turbo", 16)}
FT_BS = {"ft_small": 32, "lora_turbo": 16}  # eval_batch_size in experiments/configs


def antiphase_clips(split_tsv, zip_path, split="test"):
    """[(row, is_antiphase, corr)] for every clip of `split`, in split-file order."""
    z = zipfile.ZipFile(zip_path)
    out = []
    for r in data.read_split(split_tsv):
        if r["split"] != split:
            continue
        wav, sr = sf.read(io.BytesIO(z.read(data.SDN_FILES + r["id"] + ".wav")), dtype="float32")
        corr = None
        if wav.ndim == 2 and wav.shape[1] == 2 and wav[:, 0].std() > 0 and wav[:, 1].std() > 0:
            corr = float(np.corrcoef(wav[:, 0], wav[:, 1])[0, 1])
        text = z.read(data.SDN_FILES + r["id"] + ".txt").decode("utf-8-sig").strip()
        out.append(dict(id=r["id"], text=text, audio=data._to16k(wav, sr, stereo="auto"),
                        antiphase=data.is_antiphase(wav), corr=corr))
    return out


def load_system(system, ckpt, model_dir=None):
    import torch
    import asr
    if system in ZS:
        model, proc = asr.load(model_dir or ZS[system][0])
        return model, proc, ZS[system][1]
    if not ckpt or not os.path.isdir(ckpt):
        sys.exit(f"{system} needs --ckpt pointing to its saved checkpoint directory")
    if system == "ft_small":
        model, proc = asr.load(ckpt)
        return model, proc, FT_BS[system]
    if system == "lora_turbo":
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        cfg = json.load(open(os.path.join(ckpt, "adapter_config.json"), encoding="utf-8"))
        base_id = cfg.get("base_model_name_or_path") or "openai/whisper-large-v3-turbo"
        base = WhisperForConditionalGeneration.from_pretrained(base_id, dtype=torch.float32)
        base.generation_config.forced_decoder_ids = None  # as in run_finetune.build_model
        base.config.forced_decoder_ids = None
        model = PeftModel.from_pretrained(base, ckpt).eval()
        model.get_base_model().config.use_cache = True
        proc = WhisperProcessor.from_pretrained(ckpt)
        return model, proc, FT_BS[system]
    sys.exit(f"unknown system {system}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=sorted(list(ZS) + list(FT_BS)))
    ap.add_argument("--zip", required=True, help="local SDN Zenodo v1.1 zip")
    ap.add_argument("--split", default=os.path.join(ROOT, "splits", "sdn_split_v1.tsv"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2_redecode"))
    ap.add_argument("--control", type=int, default=0, help="also re-decode the first N unaffected test clips")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--only", choices=["antiphase", "control"], default=None)
    ap.add_argument("--batch_size", type=int, default=0, help="override the paper's eval batch size (memory)")
    ap.add_argument("--model_dir", default=None, help="local copy of a zero-shot Hub checkpoint (same files)")
    a = ap.parse_args()
    import torch
    import asr
    if a.threads:
        torch.set_num_threads(a.threads)
    asr.set_seed(42)
    clips = antiphase_clips(a.split, a.zip)
    bad = [c for c in clips if c["antiphase"]]
    print(f"[data] SDN test: {len(clips)} clips, {len(bad)} anti-phase "
          f"(corr {min(c['corr'] for c in bad):.3f} .. {max(c['corr'] for c in bad):.3f})", flush=True)
    v1 = {}
    p = os.path.join(ROOT, "results", "hyps_sdn_test", a.system + ".jsonl")
    if os.path.exists(p):
        v1 = {x["id"]: x["hyp"] for x in map(json.loads, open(p, encoding="utf-8"))}
    ctrl = [c for c in clips if not c["antiphase"]][: a.control]
    model, proc, bs = load_system(a.system, a.ckpt, a.model_dir)
    bs = a.batch_size or bs
    os.makedirs(a.out, exist_ok=True)
    for tag, samples in (("antiphase", bad), ("control", ctrl)):
        if not samples or (a.only and tag != a.only):
            continue
        t0 = time.time()
        # Same batches as asr.transcribe (clips sorted by length, then chunked), decoded one batch at a
        # time and appended to a .partial file so an interrupted run resumes where it stopped.
        part = os.path.join(a.out, f"{a.system}__{tag}.partial.jsonl")
        done = {}
        if os.path.exists(part):
            done = {x["id"]: x["hyp"] for x in map(json.loads, open(part, encoding="utf-8")) if x.get("id")}
        order = sorted(range(len(samples)), key=lambda i: len(samples[i]["audio"]))
        batches = [order[k:k + bs] for k in range(0, len(order), bs)]
        with open(part, "a", encoding="utf-8", newline="\n") as pf:
            for b, idx in enumerate(batches):
                if all(samples[i]["id"] in done for i in idx):
                    continue
                hb = asr.transcribe(model, proc, [samples[i] for i in idx], batch_size=bs, language="ar", log_every=0)
                for i, h in zip(idx, hb):
                    done[samples[i]["id"]] = h
                    pf.write(json.dumps(dict(id=samples[i]["id"], hyp=h), ensure_ascii=False) + "\n")
                pf.flush()
                print(f"    batch {b + 1}/{len(batches)}  {time.time() - t0:.0f}s", flush=True)
        hyps = [done[s_["id"]] for s_ in samples]
        with open(os.path.join(a.out, f"{a.system}__{tag}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for s, h in zip(samples, hyps):
                rec = dict(id=s["id"], ref=s["text"], hyp=h)
                if tag == "control":
                    rec["v1_hyp"] = v1.get(s["id"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.remove(part)
        print(f"[{tag}] {a.system}: {len(samples)} clips in {time.time() - t0:.0f}s", flush=True)
    info = dict(system=a.system, ckpt=a.ckpt, env=asr.env_info(), device=str(next(model.parameters()).device),
                dtype=str(next(model.parameters()).dtype), batch_size=bs, model_dir=a.model_dir, n_antiphase=len(bad), n_control=len(ctrl),
                only=a.only, stereo_mode="auto", decoding="greedy, language=ar, task=transcribe, max_new_tokens=225")
    json.dump(info, open(os.path.join(a.out, f"{a.system}__info{'_' + a.only if a.only else ''}.json"), "w", encoding="utf-8"), indent=1)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
