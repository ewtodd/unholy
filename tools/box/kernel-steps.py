#!/usr/bin/env python3
"""Per-step kernel time from a rocprofv3 kernel trace (--kernel-trace --output-format csv).

A step starts at each launch of the marker kernel (default: the first kernel the trace records), so each step is one
forward pass with a marker that runs once per pass (NemoChonk: embed_hc_kernel); the kernels before the first marker
(loading) are step 0. --names lists the kernels and their launch counts, to pick a marker. Prints, for the steps picked by --steps, the time of the kernels that take the most of
them, and the sum per step.

  kernel-steps.py TRACE.csv [--marker NAME] [--steps 0,10,-1] [--top 12]
"""
import argparse
import collections
import csv


def short(name):
    for pre in ("void ", "unholy::", "kernels::", "(anonymous namespace)::"):
        name = name.replace(pre, "")
    name = name.split("(")[0]
    return name.split("<")[0] + ("<..>" if "<" in name else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--marker", default=None, help="the kernel that starts a step (default: the trace's first)")
    ap.add_argument("--steps", default="0,1,-2,-1", help="step indices to show (negative from the end)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--names", action="store_true", help="list the kernels and their launch counts, then stop")
    a = ap.parse_args()
    rows = []
    with open(a.trace) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), short(r["Kernel_Name"])))
    rows.sort()
    if a.names:
        for n, c in collections.Counter(r[2] for r in rows).most_common():
            print(f"{c:8} {n}")
        return
    marker = a.marker or rows[0][2]
    steps, cur = [], None
    for s, e, n in rows:
        if n == marker or cur is None:
            cur = {"start": s, "end": e, "k": collections.Counter(), "n": collections.Counter()}
            steps.append(cur)
        cur["k"][n] += (e - s) / 1e6
        cur["n"][n] += 1
        cur["end"] = max(cur["end"], e)
    print(f"{len(steps)} steps (marker {marker})")
    for i in [int(x) for x in a.steps.split(",")]:
        st = steps[i]
        busy = sum(st["k"].values())
        print(f"\nstep {i % len(steps)}: wall {(st['end'] - st['start']) / 1e6:.1f} ms, kernels {busy:.1f} ms")
        for n, ms in st["k"].most_common(a.top):
            print(f"  {ms:9.1f} ms  {100 * ms / busy:5.1f}%  x{st['n'][n]:<5} {n}")


if __name__ == "__main__":
    main()
