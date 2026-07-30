"""Measure wall-clock time for the fingering optimizer (Hand.generate).

Run from the repository root so paths like ``scores/...`` resolve::

    python scripts/benchmark_hotpath.py --score scores/pachelbel_canon.xml -n 80

Compare before/after an optimization (same machine, same args)::

    git checkout <commit-before>
    python scripts/benchmark_hotpath.py -n 80 --repeats 7
    git checkout <commit-after>
    python scripts/benchmark_hotpath.py -n 80 --repeats 7

Use identical ``--score``, ``-n``, ``--beam``, ``--repeats``, and close other
apps so CPU frequency scaling does not skew results too much.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import replace
from pathlib import Path

from pianoplayer.hand import Hand
from pianoplayer.models import INote
from pianoplayer.musicxml_io import parse_musicxml
from pianoplayer.scorereader import reader


def _clone_noteseq(template: list[INote]) -> list[INote]:
    """Fresh sequence so each timed run does not reuse mutated fingering/cost."""
    return [replace(n, fingering=0, cost=0.0) for n in template]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hand.generate (optimizer hot path).")
    parser.add_argument(
        "--score",
        type=Path,
        default=Path("scores/pachelbel_canon.xml"),
        help="MusicXML path (relative to cwd or absolute).",
    )
    parser.add_argument("--beam", type=int, default=0, help="Part/beam index for reader().")
    parser.add_argument(
        "-n",
        "--n-measures",
        type=int,
        default=50,
        dest="n_measures",
        help="Number of measures to generate (more work = clearer timing diff).",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Timed iterations after warmup.")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed iterations (JIT/cache).")
    parser.add_argument("--hand-size", default="M", dest="hand_size")
    parser.add_argument(
        "--side",
        choices=("right", "left"),
        default="right",
        help="Which hand to optimize (full annotate does both).",
    )
    args = parser.parse_args()

    score = parse_musicxml(str(args.score))
    template = reader(score, beam=args.beam)
    if not template:
        raise SystemExit(f"No notes from beam {args.beam} for {args.score}")

    total_runs = args.warmup + args.repeats
    print(
        f"Loaded {len(template)} notes; will run Hand.generate {total_runs} times "
        f"({args.warmup} warmup, {args.repeats} timed). No summary until all finish.",
        flush=True,
    )

    durations: list[float] = []
    for i in range(total_runs):
        phase = "warmup" if i < args.warmup else "timed"
        print(f"  [{i + 1}/{total_runs}] {phase} starting...", flush=True)
        noteseq = _clone_noteseq(template)
        hand = Hand(side=args.side, noteseq=noteseq, size=args.hand_size)
        hand.verbose = False
        t0 = time.perf_counter()
        hand.generate(start_measure=1, nmeasures=args.n_measures)
        elapsed = time.perf_counter() - t0
        print(f"  [{i + 1}/{total_runs}] {phase} done in {elapsed:.2f}s", flush=True)
        if i >= args.warmup:
            durations.append(elapsed)

    best = min(durations)
    avg = statistics.mean(durations)
    med = statistics.median(durations)
    stdev = statistics.stdev(durations) if len(durations) > 1 else 0.0

    print("PianoPlayer Hand.generate benchmark")
    print(f"  score={args.score} beam={args.beam} side={args.side}")
    print(
        f"  notes_in_part={len(template)} n_measures={args.n_measures} "
        f"hand_size={args.hand_size}"
    )
    print(f"  repeats={args.repeats} warmup={args.warmup}")
    print(f"  seconds: best={best:.4f} median={med:.4f} mean={avg:.4f} stdev={stdev:.4f}")


if __name__ == "__main__":
    main()
