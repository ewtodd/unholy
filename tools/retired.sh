#!/usr/bin/env bash
# The engines main no longer carries: DeepSeek-V4-Flash (native MXFP4 + fp8 across both R9700s and the iGPU, DSpark
# drafts, vision) and GLM-5.3-Flash (EXL3 4.05, MTP, vision). They live on at the tag deepseek-glm-final, whose flake
# pins its whole toolchain, so building the tag gives the same binary it always did; its README has their serve
# commands and numbers. Their weights are in son-of-anton's cold storage (anton's tank/son-of-anton, mounted at /cold).
#
#   tools/retired.sh build [OUT]          nix build of the tag -> OUT (default ./result-retired): OUT/bin/unholy serves
#                                         DeepSeek-V4-Flash and GLM-5.3-Flash (and the Hy4 / NemoChonk of that day)
#   tools/retired.sh worktree DIR         a git worktree of the tag in DIR, to work on that code
#   tools/retired.sh restore deepseek|glm copy the model's weights from /cold back to /scratch (NVMe; serving from the
#                                         NFS mount works but reads at ~110 MB/s), checked against the hash list
#                                         beside them
set -euo pipefail

TAG=deepseek-glm-final
REPO=github:ewtodd/unholy
COLD=/cold

case "${1:-}" in
  build)
    out=${2:-result-retired}
    exec nix build "$REPO/$TAG" -o "$out"
    ;;
  worktree)
    [ -n "${2:-}" ] || { echo "usage: $0 worktree DIR" >&2; exit 2; }
    git fetch origin "refs/tags/$TAG:refs/tags/$TAG" 2>/dev/null || true
    exec git worktree add --detach "$2" "$TAG"
    ;;
  restore)
    case "${2:-}" in
      deepseek) src=$COLD/dsv4-ve dst=/scratch/dsv4-ve ;;
      glm) src=$COLD/glm53-flash-exl3-4.05bpw dst=/scratch/models/glm53-flash-exl3-4.05bpw ;;
      *) echo "usage: $0 restore deepseek|glm" >&2; exit 2 ;;
    esac
    [ -d "$src" ] || { echo "$src not found (is $COLD mounted?)" >&2; exit 1; }
    mkdir -p "$(dirname "$dst")"
    rsync -rt --info=progress2 "$src/" "$dst/"
    # The SHA-256 of every file as it was on /scratch before the move (paths relative to the parent directory).
    sums=$src.sha256
    if [ -f "$sums" ]; then
      (cd "$(dirname "$dst")" && sha256sum --check --quiet "$sums") && echo "$dst: every file matches $sums"
    else
      echo "$sums not found: the copy is not verified" >&2
    fi
    ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
