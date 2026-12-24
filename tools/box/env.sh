# shellcheck shell=bash disable=SC2034
# Settings and helpers shared by the son-of-anton dev scripts (sourced, not run).
# Everything they write lives under /work (the SATA dev array); /scratch holds model weights only.

: "${BOX_TREE:=/work/unholy-perf}"       # the checkout tools/box/sync.sh copies and builds
: "${BOX_DATA:=/work/data}"              # inputs made once: token ids, oracle, request sets, baselines
: "${BOX_RUNS:=/work/runs}"              # one directory per run: <date>-<label>
: "${REF_PY:=/work/env/py}"              # python with ROCm torch (tools/box/setup.sh makes it)
# Hy4.1 flash (DESIGN.md, "Hy4.1 flash"): BF16 release, its token ids, the oracle's venv (Hy4 flash was retired)
: "${HY4_MODEL:=/scratch/models/hy4.1-flash}"
: "${HY4_IDS:=$BOX_DATA/hy4/ids_code32768.bin}"  # tokenizer.json is identical to Hy4 flash's
: "${HY4_ORACLE:=$BOX_DATA/hy41/oracle/code1024}"
: "${HY4_PY:=/work/env/hy4/bin/python}"
: "${HY4_TRANSFORMERS:=ManaEstras/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098}"  # PR #50903 head
# The scripts' model defaults: Hy4.1 flash, its token ids and its routing profile (ab.sh, curve.sh, serve.sh).
: "${MODEL:=$HY4_MODEL}"
: "${IDS:=$HY4_IDS}"
: "${PROFILE:=$BOX_TREE/data/expert_profile_hy4_mixed.txt}"
: "${BUILD:=$BOX_TREE/build}"  # another tree's build: BUILD=/work/<tree>/build

# The hy4.1 instance's flags (e-workstation /etc/nixos, without host / port / name / snapshot directory).
# The cards' hot experts stay fp8 from the BF16 release; the APU's cold ones come from SPARK-4Bit NVFP4.
SERVE_FLAGS=(--apu-experts-gguf /scratch/models/hy4.1-flash-angelslim/Hy4.1-flash-SPARK-4Bit.gguf --expert-cache 32
             --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048
             --prefix-snapshots 64 --spec-drafts 7)

# run_dir LABEL: a fresh directory for one run's outputs.
run_dir() {
  local d="$BOX_RUNS/$(date +%F)-$1" n=1
  while [ -e "$d" ]; do d="$BOX_RUNS/$(date +%F)-$1.$((n++))"; done
  mkdir -p "$d"
  echo "$d"
}

# in_nix CMD...: run inside the tree's dev shell (the binaries need the TheRock ROCm environment).
in_nix() { (cd "$BOX_TREE" && exec nix develop -c "$@"); }

# stop_server PATTERN: SIGTERM to the processes whose command line matches PATTERN (pgrep -f), then wait until they
# are gone. `nix develop -c` runs its command in a session of its own, so signalling the wrapper's process group
# does not reach the server, and waiting for the wrapper returns while the server still holds the GPUs.
stop_server() {
  pkill -f "$1" || return 0
  local i
  for i in $(seq 1 120); do
    pgrep -f "$1" >/dev/null || return 0
    sleep 1
  done
  echo "stop_server: still running after 120 s: $1" >&2
  return 1
}

# llm_units: the llm-mode services this host has (unholy-<instance>, radiance-<instance>, gufo-<instance>).
llm_units() {
  systemctl list-unit-files --type=service --no-legend 'unholy-*' 'radiance-*' 'gufo-*' | awk '{print $1}'
}

# with_gpus CMD...: stop every llm-mode service, run CMD, then restore the mode that was serving, also
# when CMD fails or is interrupted. son-of-anton may manage these units without sudo (polkit).
# Inside tools/box/hold.sh, or while `llm-mode pause` holds the box, the services are already down and stay
# down: CMD just runs, once no unit is still starting or stopping (a unit winding down still holds its device
# memory).
with_gpus() {
  if [ -n "${BOX_GPUS_HELD:-}" ] || [ -e /run/llm-mode/paused ]; then
    local u
    for u in $(llm_units); do
      if [ "$(systemctl is-active "$u")" != inactive ] && [ "$(systemctl is-active "$u")" != failed ]; then
        echo "with_gpus: $u is $(systemctl is-active "$u"), not stopped" >&2
        return 1
      fi
    done
    "$@"
    return
  fi
  local mode rc=0
  mode=$(cat /var/lib/llm-mode/mode 2>/dev/null || echo dual)
  trap 'llm-mode "'"$mode"'" >/dev/null' EXIT
  trap 'exit 130' INT TERM
  # A refused stop (polkit denies it from a non-interactive ssh session) must not run CMD next to the live service,
  # also when the caller has no `set -e`.
  local u up=
  # shellcheck disable=SC2046
  systemctl stop $(llm_units) || up=1
  for u in $(llm_units); do
    case "$(systemctl is-active "$u")" in inactive | failed) ;; *) up=1 ;; esac
  done
  if [ -n "$up" ]; then
    echo "with_gpus: the llm-mode services did not stop; not running: $*" >&2
    llm-mode "$mode" >/dev/null || true
    trap - EXIT INT TERM
    return 1
  fi
  "$@" || rc=$?
  llm-mode "$mode" >/dev/null
  trap - EXIT INT TERM
  return $rc
}
