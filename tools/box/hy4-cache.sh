#!/usr/bin/env bash
# Hy4 flash's per-conversation expert cache on the box (needs every GPU free): fp8 experts on the cards, NVFP4 on the
# APU (--apu-experts-gguf), the cache off and on. Placement as production's (data/expert_profile_hy4_mixed.txt plus
# a copy of production's routing log, taken once into OUT_DIR).
#   tools/box/hy4-cache.sh OUT_DIR [stage ...]
# Stages (all by default):
#   churn   unholy-hy4-resident-test with the cache swapping at its full rate all along (UNHOLY_HY4_CACHE_MARGIN=0,
#           MIN_PICKS=-1e9): code1024 in 16-token chunks against the oracle and code4096 in 64-token chunks against its
#           fp32 twin, next to the same runs without the cache. Mean and max KL must stay in the hybrid's band; a
#           corrupted step would show as a far larger max.
#   serve   unholy serve without and with --expert-cache: tools/box/served-decode.sh twice, then REPLAY (a recorded
#           agent conversation, tools/box/replay-chat.py; default /work/data/hy4/replay/session.jsonl) for
#           REPLAY_TURNS turns; the decode speed of every request from the server's log and the cache's own share
#           (CACHES="off on" by default; SPARES spare slots per card, default 32)
SPARES=${SPARES:-32}
REPLAY=${REPLAY:-/work/data/hy4/replay/session.jsonl}
REPLAY_TURNS=${REPLAY_TURNS:-30}
CACHES=${CACHES:-off on}  # serve: which runs
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?output directory}
shift
stages=${*:-churn serve}
mkdir -p "$out"
cd "$here"
M=/scratch/models/hy4-flash-fp8
G=/scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf
P=data/expert_profile_hy4_mixed.txt
production_log=/work/unholy-snapshots/hy4/routing-log.txt
run() { nix develop -c "$@"; }
if pgrep -x unholy > /dev/null; then echo "an unholy server is running: llm-mode pause first"; exit 1; fi
[ -f "$out/production-routing-log.txt" ] || cp "$production_log" "$out/production-routing-log.txt"

if [[ " $stages " == *" churn "* ]]; then
  for o in code1024:16 code4096-fp32:64; do
    dir=/work/data/hy4/oracle/${o%%:*}
    chunk=${o#*:}
    for cache in off churn; do
      log="$out/churn-${o%%:*}-$cache.log"
      flags=()
      [ "$cache" = churn ] && flags=(--expert-cache "$SPARES")
      UNHOLY_HY4_CACHE_MARGIN=0 UNHOLY_HY4_CACHE_MIN_PICKS=-1e9 UNHOLY_HY4_CACHE_TICK_MS=20 UNHOLY_HY4_CACHE_RATE=400 \
        run ./build/unholy-hy4-resident-test --oracle "$dir" --chunk "$chunk" --profile "$P" --card-margin-gb 11.8 \
        --routing-log "$out/production-routing-log.txt" --apu-experts-gguf "$G" "${flags[@]}" > "$log" 2>&1
      echo "== ${o%%:*} chunk $chunk, cache $cache" | tee -a "$out/churn.txt"
      grep -E "mean KL|max KL|expert cache" "$log" | tee -a "$out/churn.txt"
    done
  done
fi

if [[ " $stages " == *" serve "* ]]; then
  for cache in $CACHES; do
    flags=()
    [ "$cache" = on ] && flags=(--expert-cache "$SPARES")
    log="$out/serve-cache-$cache.log"
    cp "$out/production-routing-log.txt" "$out/routing-log-$cache.txt"
    nohup nix develop -c ./build/unholy serve --model "$M" --apu-experts-gguf "$G" "${flags[@]}" --profile "$P" \
      --routing-log "$out/routing-log-$cache.txt" --max-model-len 1048576 --kv-tokens 1048576 --max-num-seqs 8 \
      --max-batch-tokens 2048 --spec-drafts 5 --prefix-snapshots 64 --port 8300 > "$log" 2>&1 < /dev/null &
    for _ in $(seq 1 120); do sleep 5; grep -q "serving\|rror" "$log" && break; done
    echo "== serve, cache $cache" | tee -a "$out/serve.txt"
    grep -E "card [01]|apu|expert cache:|loaded|rror" "$log" | tee -a "$out/serve.txt" || true
    for _ in 1 2; do tools/box/served-decode.sh "$log" 8300 600 | tee -a "$out/serve.txt"; done
    before=$(grep -c "request chatcmpl" "$log" || true)
    if [ -f "$REPLAY" ]; then
      nix shell nixpkgs#python3 -c python3 tools/box/replay-chat.py "$REPLAY" --url http://127.0.0.1:8300 \
        --model hy4-flash --max-tokens 256 --max-context 65536 --max-turns "$REPLAY_TURNS" > "$out/replay-$cache.txt"
      grep "request chatcmpl" "$log" | tail -n +$((before + 1)) |
        sed -E 's/.*\| (prompt [0-9]+, completion [0-9]+).*(decode [0-9.]+ tok\/s).*/\1 | \2/' > "$out/replay-$cache-decode.txt"
      awk '{for (i = 1; i <= NF; ++i) if ($i == "decode") {s += $(i + 1); n++}} END {if (n) printf "replay: %d turns, mean decode %.1f tok/s\n", n, s / n}' \
        "$out/replay-$cache-decode.txt" | tee -a "$out/serve.txt"
    fi
    curl -s http://127.0.0.1:8300/unholy/routing_share | head -2 | tee -a "$out/serve.txt"
    pkill -f -- "build/unholy serve" || true  # the dev server only, by its command line
    for _ in $(seq 1 60); do pgrep -f -- "build/unholy serve" > /dev/null || break; sleep 2; done
    if pgrep -f -- "build/unholy serve" > /dev/null; then echo "unholy did not exit after SIGTERM"; exit 1; fi
    grep "expert cache: last" "$log" | tail -5 | tee -a "$out/serve.txt" || true
    sleep 5
  done
fi
