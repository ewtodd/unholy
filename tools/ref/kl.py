"""KL(a || b) and top-1 agreement between two f32 logits files [S, V].

    python3 tools/ref/kl.py a/logits.bin b/logits.bin [vocab]

Reads both files memory-mapped, a block of rows at a time (float64 per block), so large vocabularies and long
dumps fit in a few hundred MB.
"""
import sys

import numpy as np


def log_softmax(x):
    m = x.max(1, keepdims=True)
    return x - (np.log(np.exp(x - m).sum(1, keepdims=True)) + m)


def main():
    V = int(sys.argv[3]) if len(sys.argv) > 3 else 129280
    a = np.memmap(sys.argv[1], dtype=np.float32, mode="r").reshape(-1, V)
    b = np.memmap(sys.argv[2], dtype=np.float32, mode="r").reshape(-1, V)
    rows = max(1, (64 << 20) // (V * 8))
    kl, agree = [], 0
    for r0 in range(0, a.shape[0], rows):
        ca = a[r0: r0 + rows].astype(np.float64)
        cb = b[r0: r0 + rows].astype(np.float64)
        la, lb = log_softmax(ca), log_softmax(cb)
        kl.append((np.exp(la) * (la - lb)).sum(1))
        agree += int((ca.argmax(1) == cb.argmax(1)).sum())
    kl = np.concatenate(kl)
    print(f"{len(kl)} positions: mean KL {kl.mean():.3e}  median {np.median(kl):.3e}  "
          f"p99 {np.quantile(kl, 0.99):.3e}  max {kl.max():.3e}  top-1 agreement {agree / len(kl) * 100:.2f}%")


if __name__ == "__main__":
    main()
