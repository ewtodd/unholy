#!/usr/bin/env bash
# Hy4 flash's routed-expert formats side by side on the box (needs every GPU free): fp8 (the release), fp8 on the cards
# with NVFP4 on the APU (--apu-experts-gguf), NVFP4 everywhere (--experts-gguf). The placement is production's:
# data/expert_profile_hy4_mixed.txt plus a copy of production's routing log, taken once into OUT_DIR (the runs never
# write production's file).
#   tools/box/hy4-formats.sh OUT_DIR [stage ...]
# Stages (all by default):
#   logits  unholy-hy4-resident-test per format: code1024 against the oracle, code4096 against its fp32 twin (KL, top-1;
#           UNHOLY_HY4_REMOTE_STATS=1 for the pairs the cards took). CARD_MARGIN_GB (default 2): 11.8 leaves the cards
#           the expert room serve has beside its 1M-token pool (the test's own cache is small)
#   serve   unholy serve per format on port 8300, drafts on with the format's default rule (the hybrid also at 0.2 and
#           0.4): tools/box/served-decode.sh twice each, then the server's /unholy/routing_share
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?output directory}
shift
stages=${*:-logits serve}
mkdir -p "$out"
cd "$here"
M=/scratch/models/hy4-flash-fp8
G=/scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf
P=data/expert_profile_hy4_mixed.txt
production_log=/work/unholy-snapshots/hy4/routing-log.txt
code1024=/work/data/hy4/oracle/code1024
code4096=/work/data/hy4/oracle/code4096-fp32
run() { nix develop -c "$@"; }
if pgrep -x unholy > /dev/null; then echo "an unholy server is running: llm-mode pause first"; exit 1; fi
[ -f "$out/production-routing-log.txt" ] || cp "$production_log" "$out/production-routing-log.txt"

format_flags() {
  case "$1" in
    fp8) ;;
    hybrid) echo --apu-experts-gguf "$G" ;;
    nvfp4) echo --experts-gguf "$G" ;;
  esac
}

if [[ " $stages " == *" logits "* ]]; then
  for fmt in fp8 hybrid nvfp4; do
    for o in code1024 code4096; do
      dir=$([ "$o" = code1024 ] && echo "$code1024" || echo "$code4096")
      log="$out/logits-$fmt-$o.log"
      # shellcheck disable=SC2046
      UNHOLY_HY4_REMOTE_STATS=1 run ./build/unholy-hy4-resident-test --oracle "$dir" --chunk 512 --profile "$P" \
        --card-margin-gb "${CARD_MARGIN_GB:-2}" --routing-log "$out/production-routing-log.txt" $(format_flags "$fmt") > "$log" 2>&1
      echo "== $fmt $o"
      grep -E "predicted routing|remote|mean KL" "$log" | tee -a "$out/logits.txt"
    done
  done
fi

if [[ " $stages " == *" serve "* ]]; then
  for case_ in fp8 hybrid nvfp4 hybrid:0.2 hybrid:0.4; do
    fmt=${case_%%:*}
    conf=${case_#*:}
    extra=()
    [ "$conf" != "$case_" ] && extra=(--spec-min-conf "$conf")
    label=${case_/:/-}
    log="$out/serve-$label.log"
    cp "$out/production-routing-log.txt" "$out/routing-log-$label.txt"
    # shellcheck disable=SC2046
    nohup nix develop -c ./build/unholy serve --model "$M" $(format_flags "$fmt") "${extra[@]}" --profile "$P" \
      --routing-log "$out/routing-log-$label.txt" --max-model-len 1048576 --kv-tokens 1048576 --max-num-seqs 8 \
      --max-batch-tokens 2048 --spec-drafts 5 --prefix-snapshots 64 --port 8300 > "$log" 2>&1 < /dev/null &
    for _ in $(seq 1 120); do sleep 5; grep -q "serving\|rror" "$log" && break; done
    echo "== serve $label"
    grep -E "card [01]|apu|routed experts|loaded|rror" "$log" | tee -a "$out/decode.txt" || true
    for _ in 1 2; do tools/box/served-decode.sh "$log" 8300 600 | tee -a "$out/decode.txt"; done
    curl -s http://127.0.0.1:8300/unholy/routing_share | head -1 | tee -a "$out/decode.txt"
    pkill -f -- "build/unholy serve" || true  # the dev server only, by its command line
    for _ in $(seq 1 60); do pgrep -f -- "build/unholy serve" > /dev/null || break; sleep 2; done
    if pgrep -f -- "build/unholy serve" > /dev/null; then echo "unholy did not exit after SIGTERM"; exit 1; fi
    sleep 5
  done
fi
