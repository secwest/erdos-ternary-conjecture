"""Run reproducible random samples of full TreeSearch blocks."""
import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import random
import runpy
import secrets
import tempfile
import time
import sys
from datetime import datetime, timezone


BLOCK_SIZE = 1 << 64
VERIFIED_BLOCKS = 2883


class Transcript:
    """Mirror the runner's output to the console and a line-buffered log."""

    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, value):
        self.console.write(value)
        return self.log.write(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


def sample_blocks(count, first, last, seed):
    # Floyd's algorithm samples distinct indices without materializing the
    # population. The default population is too large for len(range(...)).
    rng = random.Random(seed)
    population = last - first + 1
    selected = set()
    blocks = []
    for bound in range(population - count, population):
        draw = rng.randrange(bound + 1)
        index = bound if draw in selected else draw
        selected.add(index)
        blocks.append(first + index)
    rng.shuffle(blocks)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, help="number of blocks, or prompt if omitted")
    parser.add_argument("--first-block", type=int, default=0)
    parser.add_argument("--last-block", type=int, default=VERIFIED_BLOCKS - 1,
                        help="last eligible block (default: 2882)")
    parser.add_argument("--seed", type=int, help="reuse a seed to repeat a sample")
    parser.add_argument("--output-dir", type=Path, default=Path("random-runs"))
    args = parser.parse_args()
    first, last = args.first_block, args.last_block
    if not 0 <= first <= last < BLOCK_SIZE:
        parser.error("block bounds must be ordered unsigned 64-bit integers")
    count = args.blocks
    if count is None:
        while True:
            try:
                reply = input("How many random blocks? Enter q to quit. > ").strip()
            except EOFError:
                return 0
            if reply.lower() == "q":
                return 0
            if reply.isascii() and reply.isdecimal() and len(reply) <= 20:
                count = int(reply)
                if 1 <= count <= last - first + 1:
                    break
            print(f"Enter an integer from 1 through {last - first + 1:,}.")
    if not 1 <= count <= last - first + 1:
        parser.error("block count must fit the sampling interval")

    seed = args.seed if args.seed is not None else secrets.randbits(64)
    blocks = sample_blocks(count, first, last, seed)
    source = Path(__file__).resolve().parent
    engine = runpy.run_path(str(source / "erdos-ternary-gpu.py"))
    search = engine["run_search"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="sample-", dir=args.output_dir)).resolve()
    search.__globals__["PROGRESS"] = run_dir / "progress.json"
    manifest = run_dir / "run.json"
    source_hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("random-blocks.py", "erdos-ternary-gpu.py", "erdos-ternary-gpu.cu")
    }
    state = dict(seed=str(seed), first_block=str(first), last_block=str(last),
                 sampled_blocks=[str(b) for b in blocks], source_sha256=source_hashes,
                 results=[], status="running")

    def save():
        engine["write_checkpoint"](manifest, state)

    save()
    print(f"Sampling {count:,} distinct blocks. Seed {seed}.", flush=True)
    print(f"Run manifest: {manifest}", flush=True)
    started = time.perf_counter()
    for i, block in enumerate(blocks, 1):
        start = block * BLOCK_SIZE
        end = start + BLOCK_SIZE - 1
        print(f"\nSample {i:,}/{count:,}, block {block:,}", flush=True)
        tick = time.perf_counter()
        log_path = run_dir / f"block-{block}.log"
        utc_start = datetime.now(timezone.utc).isoformat()
        try:
            with log_path.open("x", encoding="utf-8", buffering=1) as log:
                with contextlib.redirect_stdout(Transcript(sys.stdout, log)):
                    print(f"Block {block} ({start} through {end}, inclusive).")
                    print(f"Started UTC: {utc_start}")
                    status = search(start, end)
                    print(f"Finished UTC: {datetime.now(timezone.utc).isoformat()}")
                    print(f"Exit code: {status}")
                log.flush()
                os.fsync(log.fileno())
        except KeyboardInterrupt:
            state["status"] = "interrupted"
            save()
            print("\nInterrupted. Results from completed blocks are saved.", flush=True)
            return 130
        state["results"].append(dict(block=str(block), first_exponent=str(start),
                                     last_exponent=str(end), exit_code=status,
                                     transcript=log_path.name,
                                     transcript_sha256=hashlib.sha256(log_path.read_bytes()).hexdigest(),
                                     seconds=time.perf_counter() - tick))
        if status not in (0, 3):
            state["status"] = "counterexample" if status == 1 else "incomplete"
            save()
            return status
        save()

    unresolved = sum(row["exit_code"] == 3 for row in state["results"])
    state["status"] = "complete_with_unresolved" if unresolved else "complete"
    state["seconds"] = time.perf_counter() - started
    save()
    print(f"\nFinished {count:,} sampled blocks in {engine['format_duration'](state['seconds'])}.")
    print(f"Blocks with unresolved candidates: {unresolved:,}. Results: {manifest}")
    return 3 if unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
