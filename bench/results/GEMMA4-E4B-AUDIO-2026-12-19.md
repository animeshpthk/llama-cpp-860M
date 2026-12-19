# Gemma-4 E4B audio input smoke — 2026-12-19

Question: does the local Gemma-4 E4B stack actually load and use its audio
encoder on the rebased baseline (source `d830ee1d3`)?

## Evidence

- `gemma-4-E4B-it-mmproj-BF16.gguf` metadata: `clip.has_audio_encoder = 1`,
  `clip.audio.projector_type = gemma4a`, `projection_dim = 2560`,
  `embedding_length = 1024`, `feed_forward_length = 4096`, `block_count = 12`,
  `head_count = 8`, `num_mel_bins = 128`.
- The other local mmproj files are vision-only:
  - `Gemma4-26B-A4B-mmproj-BF16.gguf`: `gemma4v` only.
  - `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`: `muse-glimmer-1.5` only.
  - `Qwen4-35B-A3B-mmproj-BF16.gguf`: vision only.
- Baseline supports the encoder: `tools/mtmd/models/gemma4a.cpp`,
  `tools/mtmd/mtmd-audio.cpp` (`mtmd_audio_preprocessor_gemma4a`).
- Input: `/tmp/opencode/gemma-audio-smoke-16k.wav`, 16 kHz mono PCM generated
  with `espeak-ng` saying "The quick brown fox jumps over the lazy dog. The
  secret number is seven four two."

Command (tester, ROCm0, q8_0/q8_0, build-igpu binary, no other GPU job):

```bash
env LD_LIBRARY_PATH=/var/home/fine/llama-swap/bench/direct/dist/rocm/lib \
  GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1 \
  build-igpu/bin/llama-mtmd-cli \
  -m /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
  -mm /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-mmproj-BF16.gguf \
  --device ROCm0 -ngl 999 -t 7 -fa on -c 4096 -ctk q8_0 -ctv q8_0 --jinja \
  --audio /tmp/opencode/gemma-audio-smoke-16k.wav \
  -p "What is the secret number mentioned in this audio? Reply with the digits only." \
  -n 64 --temp 0 --top-k 1
```

Result: exit 0, log `/tmp/opencode/smoke/gemma-e4b-audio.log`:
- `init_audio: audio input is in experimental stage and may have reduced
  quality` (upstream discussion 13759).
- `encoding mtmd batch, n_chunks = 1 (done = 1, total = 3)`;
  `mtmd batch encoding done in 928 ms`.
- Generated reasoning reproduced the audio content: "A quick brown fox jumped
  over the lazy dog. The secret number is 742." (truncated at 64 tokens while
  still in the thought channel; prompt wording asked for digits only but output
  was cut off before final answer).

## Verdict

E4B audio input is **supported and works** on this baseline (experimental
quality caveat), and E4B is currently the only local model with an audio
encoder. If audio input is wanted, keep one E4B configuration as the audio /
lightweight model; its speed and memory disadvantage versus 26B for text/vision
does not justify it otherwise. Re-test with real speech and a longer output cap
before relying on audio quality; prune extra E4B variants unless they serve a
distinct role.
