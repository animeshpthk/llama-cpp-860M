#!/usr/bin/env bash
# Re-run the KLD gate with a working probability parser.
#
# The harness had never measured anything: kv_kld asked for n_probs without
# post_sampling_probs, so the server returned "top_logprobs"/"logprob" while the
# parser looked for "top_probs"/"prob". Every probs dict was empty, so
# `meankld=0.000000` and `top1_match=N/N` were both vacuous -- including the
# "KLD 0.000000" evidence quoted in the docs. kv_kld.py is fixed; this reruns the
# gate and parks the void results next to the new ones.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
exec >>"$ROOT/results/rerun-kld.log" 2>&1

SUF="void-$(date +%Y%m%dT%H%M)"
echo
echo "=== KLD rerun start $(date -Is) (parking void outputs as *-$SUF) ==="
for f in kld-corpus.log kld-corpus-summary.txt quality-gate.txt; do
  [ -f "results/$f" ] && mv "results/$f" "results/${f%.*}-$SUF.${f##*.}" && echo "moved $f"
done

# Grammar check: one request against the fix, before spending 40 minutes.
python3 - <<'PY'
import sys
sys.path.insert(0, "/var/home/fine/llama-swap/bench/direct")
import kv_kld
print("kv_kld has post_sampling_probs:",
      "post_sampling_probs" in open(kv_kld.__file__).read())
PY

bash run_kld_corpus.sh
echo "=== quality gate $(date -Is) ==="
python3 quality_gate.py
echo "=== KLD rerun done $(date -Is) ==="