#!/usr/bin/env bash
# The prefix store on the box (needs the model's devices free: llm-mode pause): a document turn and a follow-up that
# extends it (store-check.py, greedy, with logprobs, drafts off) against (A) the server without a prefix cache (timings
# only: its chunking differs), (B) with the store in a fresh directory (turn 1 computed, turn 2 resumed from memory) and
# (C) the same store after a restart, turn 2 then turn 1, both resumed from disk. C's replies and logprobs must match
# B's bit for bit.
#   tools/box/store-check.sh OUT_DIR [nemochonk|hy4] [store-check.py flags, e.g. --chars 400000]
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?output directory}
fam=${2:-nemochonk}
shift $(($# < 2 ? $# : 2))
mkdir -p "$out"
cd "$here"
if [ "$fam" = nemochonk ]; then
  envs=(HIP_VISIBLE_DEVICES=2 UNHOLY_NEMOCHONK_SHORTLIST="$here/data/nemochonk_draft_shortlist.txt")
  flags=(--model /scratch/models/nemochonk-nano-95b-a7b-preview --served-model-name nemochonk-nano --kv-tokens 1048576
         --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 4096 --spec-drafts 3)
  snaps=32
  name=nemochonk-nano
  effort=low
else
  envs=(HIP_VISIBLE_DEVICES=0,1,2)  # (no --expert-cache: it moves experts while serving, so placements would differ)
  flags=(--model /scratch/models/hy4-flash-fp8 --served-model-name hy4-flash
         --apu-experts-gguf /scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf
         --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048 --spec-drafts 5
         --profile data/expert_profile_hy4_mixed.txt)
  snaps=64
  name=hy4-flash
  effort=none  # (Hy4 takes none or high)
fi
port=8390
pid=
trap 'if [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null; then stop; fi' EXIT
start() {  # LABEL [unholy serve flags]: in the background, waits until it serves
  local log="$out/serve-$1.log"
  shift
  rm -f "$out/pid"
  nohup nix develop -c bash -c 'echo $$ > "$1"; shift; exec env "$@"' _ "$out/pid" "${envs[@]}" ./build/unholy serve \
    "${flags[@]}" --host 127.0.0.1 --port "$port" "$@" > "$log" 2>&1 < /dev/null &
  for _ in $(seq 1 300); do
    sleep 2
    if grep -q "^serving " "$log"; then break; fi
    if grep -qE "^error|terminate called" "$log"; then
      tail -5 "$log"
      return 1
    fi
  done
  pid=$(cat "$out/pid")
  grep -E "prefix store|loaded" "$log" || true
}
stop() {  # SIGTERM, then waits (the store's queued writes are flushed on the way out)
  kill -TERM "$pid"
  for _ in $(seq 1 180); do
    if ! kill -0 "$pid" 2> /dev/null; then
      pid=
      return 0
    fi
    sleep 1
  done
  echo "server $pid still running" >&2
  return 1
}
client() {
  /work/env/py tools/box/store-check.py --url "http://127.0.0.1:$port" --model "$name" --effort "$effort" --out "$out/$1.json" \
    "${@:2}"
}
nodraft=(--spec-drafts 0)  # drafts change the step shapes, which moves logits at the noise level

echo "== A: no prefix cache"
start A --prefix-snapshots 0 "${nodraft[@]}"
client A "$@"
stop
echo "== B: the store, fresh"
rm -rf "$out/store"
start B --prefix-snapshots "$snaps" --snapshot-dir "$out/store" "${nodraft[@]}"
client B "$@"
stop
du -sh "$out/store"
echo "== C: the same store after a restart"
start C --prefix-snapshots "$snaps" --snapshot-dir "$out/store" "${nodraft[@]}"
client C --order 21 "$@"
stop
grep -hE "request .*cached|prefix store" "$out"/serve-C.log | cut -c1-200 || true
/work/env/py - "$out" << 'EOF'
import json, sys
d = sys.argv[1]
r = {k: json.load(open(f"{d}/{k}.json")) for k in "ABC"}
bad = 0
for t in ("turn1", "turn2"):
    a, b, c = r["A"][t], r["B"][t], r["C"][t]
    same = b["text"] == c["text"] and b["reasoning"] == c["reasoning"]
    diff = max((abs(x - y) for x, y in zip(b["logprobs"], c["logprobs"])), default=0.0)
    bad += not same or len(b["logprobs"]) != len(c["logprobs"]) or diff != 0.0 or c["cached"] == 0
    print(f"{t}: C (from disk) vs B: text {'same' if same else 'DIFFERS'}, {len(c['logprobs'])} tokens, max |logprob diff| "
          f"{diff:.3g}; cached A {a['cached']} B {b['cached']} C {c['cached']} of {c['prompt']}; "
          f"{a['seconds']:.1f} / {b['seconds']:.1f} / {c['seconds']:.1f} s")
print("store check:", "BAD" if bad else "ok")
EOF
