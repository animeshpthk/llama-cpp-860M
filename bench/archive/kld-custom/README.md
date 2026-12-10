# Archived custom KLD benches — DO NOT USE AS A GATE

These were superseded on 2026-12-10 by the upstream tool:

    ../kld_upstream.sh

or directly:

    llama-perplexity -m base.gguf -f corpus -c 512 --chunks 4 \
      --save-all-logits base.kld
    llama-perplexity -m test.gguf -f corpus -c 512 --chunks 4 \
      --kl-divergence --kl-divergence-base base.kld

Why they are archived:

- `kld_full.py`/`kld_recompute.py` ran two live servers per comparison; one run
  returned identical distributions at all 1000 positions (a fake 0.000000),
  which the same-binary and off-sample controls did not reproduce.
- `kld_corpus.py`/`kld_teacher.py`/`quality_gate.py`/`patch_kld.py` were the old
  top-k path, which charged ~20.7 nats per top-20 boundary swap.
- `noise_floor.py` quoted a floor that had no saved data file.

The upstream tool gives full-vocab KLD with mean/median/99.9/max and top-p
agreement, and is what llama.cpp's quantization PRs use. `kv_kld.py` is *not*
archived: it is the shared server-opts helper used by decode/quality/agentic.
