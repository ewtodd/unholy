#!/usr/bin/env bash
# Hy4 flash TP2 (docs/PLAN-hy4-tp2.md) on the box, needs every GPU free. fp8 experts on the cards, NVFP4 on the APU,
# production's placement (data/expert_profile_hy4_mixed.txt plus PLACEMENT_LOG, a fixed copy of a routing log).
#   tools/box/hy4-tp2.sh OUT_DIR [stage ...]
# Stages (all by default):
#   identity  without --tp2, the 2026-12-02 hybrid code1024 run again (same flags, same routing-log copy): the KL line
#             must equal /work/runs/2026-12-02-hy4-formats/logits-hybrid-code1024.log's (the layer split unchanged)
#   logits    --tp2 against the oracle: code1024 in 512-token chunks, code1024 in 16 (every row through the few-row
#             kernels), code4096 against its fp32 twin; UNHOLY_HY4_TP2_CHECK=1 (the cards' streams compared per step)
#   spec      --tp2, DFly2 greedy at 4096 context, drafted first then plain: the two must agree (200 of 200)
#   curve     unholy-curve at 32k, steps of 1 / 2 / 4 / 6 / 8 tokens, without and with --tp2 (card margin 9.7: serve's
#             expert room beside a 1M-token pool, KV copied)
#   serve     unholy serve --tp2 1 with production's flags but KV_TOKENS (default 524288): tools/box/served-decode.sh
#             twice and the replay of tools/box/hy4-cache.sh, beside the same without --tp2
PLACEMENT_LOG=${PLACEMENT_LOG:-/work/runs/2026-12-02-hy4-formats/production-routing-log.txt}
KV_TOKENS=${KV_TOKENS:-524288}
REPLAY=${REPLAY:-/work/data/hy4/replay/session.jsonl}
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?output directory}
shift
stages=${*:-identity logits spec curve serve}
mkdir -p "$out"
cd "$here"
M=/scratch/models/hy4-flash-fp8
G=/scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf
P=data/expert_profile_hy4_mixed.txt
O=/work/data/hy4/oracle
run() { nix develop -c "$@"; }
if pgrep -x unholy > /dev/null; then echo "an unholy server is running: llm-mode pause first"; exit 1; fi
test_flags=(--profile "$P" --routing-log "$PLACEMENT_LOG" --apu-experts-gguf "$G")

if [[ " $stages " == *" identity "* ]]; then
  run ./build/unholy-hy4-resident-test --oracle "$O/code1024" --chunk 512 "${test_flags[@]}" > "$out/identity.log" 2>&1
  echo "== identity (layer split): now / 2026-12-02 before TP2" | tee -a "$out/summary.txt"
  grep "mean KL" "$out/identity.log" | tee -a "$out/summary.txt"
  grep "mean KL" /work/runs/2026-12-02-hy4-formats/logits-hybrid-code1024.log | tee -a "$out/summary.txt"
fi

if [[ " $stages " == *" logits "* ]]; then
  for o in code1024:512 code1024:16 code4096-fp32:512; do
    dir=$O/${o%%:*}
    chunk=${o#*:}
    log="$out/tp2-${o%%:*}-$chunk.log"
    UNHOLY_HY4_TP2_CHECK=1 run ./build/unholy-hy4-resident-test --oracle "$dir" --chunk "$chunk" "${test_flags[@]}" --tp2 \
      > "$log" 2>&1 || true
    echo "== tp2 ${o%%:*}, chunk $chunk" | tee -a "$out/summary.txt"
    grep -E "card [01]|apu \(|mean KL|max KL|TP2 check|rror" "$log" | head -12 | tee -a "$out/summary.txt"
  done
fi

if [[ " $stages " == *" spec "* ]]; then
  run ./build/unholy-hy4-resident-test --oracle "$O/code4096" --chunk 512 "${test_flags[@]}" --tp2 --spec 200 \
    --spec-only draft-first > "$out/spec.log" 2>&1 || true
  echo "== tp2 spec" | tee -a "$out/summary.txt"
  tail -5 "$out/spec.log" | tee -a "$out/summary.txt"
fi

if [[ " $stages " == *" curve "* ]]; then
  for tp in 0 1; do
    run ./build/unholy-curve --model "$M" --profile "$P" --ids /work/data/hy4/ids_code32768.bin --ctx 32768 --chunk 2048 \
      --probes 32768 --decode-steps 16 --decode-tokens 1,2,4,6,8 --apu-experts-gguf "$G" --routing-log "$PLACEMENT_LOG" \
      --card-margin-gb 9.7 --tp2 "$tp" > "$out/curve-tp2-$tp.log" 2>&1 || true
    echo "== curve, tp2 $tp" | tee -a "$out/summary.txt"
    grep -E "card [01]|apu \(|decode at|prefill .* tokens in|rror" "$out/curve-tp2-$tp.log" | tee -a "$out/summary.txt"
  done
fi

if [[ " $stages " == *" serve "* ]]; then
  for tp in 0 1; do
    log="$out/serve-tp2-$tp.log"
    cp "$PLACEMENT_LOG" "$out/routing-log-$tp.txt"
    nohup nix develop -c ./build/unholy serve --model "$M" --apu-experts-gguf "$G" --profile "$P" --tp2 "$tp" \
      --routing-log "$out/routing-log-$tp.txt" --max-model-len 1048576 --kv-tokens "$KV_TOKENS" --max-num-seqs 8 \
      --max-batch-tokens 2048 --spec-drafts 5 --prefix-snapshots 64 --port 8300 > "$log" 2>&1 < /dev/null &
    for _ in $(seq 1 120); do sleep 5; grep -q "serving\|rror" "$log" && break; done
    echo "== serve, tp2 $tp, kv $KV_TOKENS" | tee -a "$out/summary.txt"
    grep -E "card [01]|apu \(|loaded|rror" "$log" | tee -a "$out/summary.txt" || true
    if grep -q serving "$log"; then
      for _ in 1 2; do tools/box/served-decode.sh "$log" 8300 600 | tee -a "$out/summary.txt"; done
      before=$(grep -c "request chatcmpl" "$log" || true)
      if [ -f "$REPLAY" ]; then
        nix shell nixpkgs#python3 -c python3 tools/box/replay-chat.py "$REPLAY" --url http://127.0.0.1:8300 \
          --model hy4-flash --max-tokens 256 --max-context 65536 --max-turns 30 > "$out/replay-$tp.txt" 2>&1 || true
        grep "request chatcmpl" "$log" | tail -n +$((before + 1)) | grep -oE "decode [0-9.]+ tok/s.*[0-9.]+ tok/step" |
          awk '{split($0, a, " "); n++; s += 1000 * $(NF - 1) / a[2]} END {if (n) printf "replay: %d turns, %.1f ms a step\n", n, s / n}' |
          tee -a "$out/summary.txt"
      fi
    fi
    pkill -f -- "build/unholy serve" || true  # the dev server only, by its command line
    for _ in $(seq 1 60); do pgrep -f -- "build/unholy serve" > /dev/null || break; sleep 2; done
    if pgrep -f -- "build/unholy serve" > /dev/null; then echo "unholy did not exit after SIGTERM"; exit 1; fi
    sleep 5
  done
fi
