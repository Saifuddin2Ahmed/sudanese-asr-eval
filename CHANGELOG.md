# Changelog

## 1.1.0 (2026-11-26): anti-phase stereo fix, paper v2

### The bug

`experiments/data.py::_to16k` reduced stereo clips to mono by averaging the two channels. In the
SDN corpus (Zenodo v1.1), 230 of the clips in our split are stored as **anti-phase stereo**: one
channel is a sign-inverted copy of the other (Pearson r between −0.81 and −0.996, mid energy
9.7–26.9 dB below side energy). Averaging cancels their speech almost completely, so every system
was scored on near-silent audio for those clips.

| Split | Clips | Anti-phase clips |
|---|---|---|
| train | 2,695 | 57 |
| dev | 302 | 115 |
| test | 369 | 58 (all from programme `wb`, episode 03; speakers 17, 20 and 26) |

All other stereo clips in the split are in phase (r ≥ 0.5), so the two groups are cleanly separated.

**How it was found:** while scoring a commercial ASR API (Deepgram nova-3) on the exact audio our
loader produces, all 58 affected test clips came back empty; with the original files, or with the
first channel only, they were transcribed normally. The per-clip channel correlation then
identified the same 230 clips across all splits. The list is in `splits/sdn_antiphase_v1.1.tsv`.

### What changed in the code

- `experiments/data.py`: new `is_antiphase()` and `downmix()`. The default mode `auto` uses
  (L − R) / 2 for anti-phase two-channel clips and the channel mean otherwise. The v1 behaviour
  is kept as mode `mean` (`--stereo mean` on both runners, or `SUDANESE_ASR_STEREO=mean`) only to
  reproduce v1.
- `experiments/run_zeroshot.py`, `experiments/run_finetune.py`: `--stereo {auto,mean}` flag; the
  mode in use is printed at start-up. Notebooks regenerated.
- `tests/test_stereo_downmix.py`: unit tests for detection, the fixed downmix and the v1 mode.
- `scripts/redecode_antiphase.py`: re-decodes only the anti-phase test clips with the paper's
  decoding protocol, plus optional unaffected control clips to measure re-decoding drift.
- `scripts/splice_v2.py`: replaces the affected clips in `results/hyps_sdn_test/` (clip order
  kept), archives the v1 files in `results/v1/` and rewrites `results/per_clip/*__sdn_test.tsv`.
- `scripts/reproduce_paper.py`: writes `results/paper_numbers_v2.json` by default; `--v1`
  reproduces `results/paper_numbers.json` (paper v1) from the archived counts.
- `scripts/make_wer_figure.py`: draws the paper's WER figure from `paper_numbers_v2.json`.
- `tests/test_released_results.py`: checks v1 hypotheses against the Kaggle JSONs and v2
  hypotheses against `paper_numbers_v2.json`.

### What changed in the numbers

- **SDN test:** the 58 affected clips were re-decoded for all seven Whisper systems with the
  checkpoints and decoding settings of v1; the other 311 hypotheses are unchanged. Every changed
  number is listed in `results/v1_vs_v2_sdn_test.md`.
- **OOOK-Eval:** unchanged (its audio is mono and was never affected).

### What was not redone

- The fine-tuned models (full FT small, LoRA turbo) were **not retrained**. Their training data
  contained the 57 affected train clips as near-silent audio with full transcripts, and their
  checkpoint selection used a dev set in which 115 of 302 clips were affected. Retrained models
  could score differently on both test sets.
- The v2 re-decoding ran on a laptop CPU in fp32 (Transformers 4.56.2, PEFT 0.17.1), not on the
  Kaggle T4 in fp16. PyTorch 2.11 (CPU) was used for small, full FT small, turbo and LoRA turbo;
  it crashed intermittently on this machine, so medium, large-v3 and large-v2 used PyTorch 2.6
  (CPU). large-v3 and large-v2 were decoded one clip at a time (batch size 1) to fit in 16 GB of RAM.
  The settings of each run are in `results/v2_redecode/*__info*.json`. Re-decoded unaffected
  control clips show how close this is to the original run; see
  `results/v2_redecode/control_summary.json`.
- The SDN-test hypotheses of Deepgram nova-3 (not part of the paper) were also corrected: the 58
  clips were sent again with the fixed audio and the same request parameters.
