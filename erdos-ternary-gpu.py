"""Search Erdos's ternary-digit conjecture over a 128-bit exponent range."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

# Keep NVRTC compilation in memory so the script also works with a read-only home.
os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
import cupy as cp
import numpy as np

try:
    from gmpy2 import powmod
except ImportError:
    powmod = pow

WORD = 1 << 64
MASK = WORD - 1
MAX_EXPONENT = (1 << 128) - 1
BLOCK = 128
CAPACITY = 16384
KNOWN = {0, 2, 8}


def contains_two(n):
    while n:
        n, digit = divmod(n, 3)
        if digit == 2:
            return True
    return False


class GpuSearch:
    def __init__(self, limit, low_digits=None, root_depth=None, *, exponent_start=0):
        if not (0 <= limit <= MASK and 0 <= exponent_start <= MAX_EXPONENT - limit):
            raise ValueError("GPU block must fit in the 128-bit exponent range and have 64-bit offsets")
        self.exponent_start = exponent_start
        self.offset_limit = limit
        # Use a complete ternary period for medium intervals. A uniform
        # traversal avoids divergent paths at the last few tree levels.
        if low_digits is None:
            low_digits = 39
            for digits in range(39, 34, -1):
                if limit + 1 >= 2 * 3**(digits - 1):
                    low_digits = digits
                    break
        if root_depth is None:
            free_memory, _ = cp.cuda.runtime.memGetInfo()
            free_memory += cp.get_default_memory_pool().free_bytes()
            if low_digits == 35 and free_memory >= 2 * 1024**3:
                root_depth = 26
            elif limit >= 10**18 and free_memory >= 5 * 1024**3:
                root_depth = 28
            elif limit >= 10**17 and free_memory >= 2 * 1024**3:
                root_depth = 26
            else:
                root_depth = 23 if limit <= 10**16 else 24
        self.base = 3**low_digits
        self.modulus = self.base**2
        self.period = 2 * 3**(low_digits - 1)
        base, modulus = self.base, self.modulus
        code = Path(__file__).with_suffix(".cu").read_text(encoding="ascii")
        self.module = cp.RawModule(code=code, options=(
            "--std=c++14", f"-DLOW_DIGITS={low_digits}", f"-DROOT_DEPTH={root_depth}"))
        self.expand = self.module.get_function("expand")
        self.search = self.module.get_function("search")
        self.search_full = self.module.get_function("search_full")
        self.check_powers = self.module.get_function("check_powers")
        suffix_kernel = self.module.get_function("make_suffix")
        inverse = pow(base, -1, WORD)
        for name, value in {
            "modulus_lo": modulus & MASK,
            "modulus_hi": modulus >> 64,
            "inv_low": inverse,
            "neg_inv_low": -inverse & MASK,
            "neg_inv_modulus": -pow(modulus, -1, WORD) & MASK,
        }.items():
            self.upload(name, np.array([value], dtype=np.uint64))
        increment = (pow(2, self.period, modulus) - 1) // base * WORD % base
        self.upload("period_increment", np.array([increment], dtype=np.uint64))

        levels = np.zeros((low_digits + 1, 5), dtype=np.uint64)
        for depth in range(1, low_digits + 1):
            power = 3**depth
            period = 2 * 3**(depth - 1)
            jump1 = pow(2, period, base) * WORD % base
            jump2 = pow(2, 2 * period, base) * WORD % base
            levels[depth] = (power, WORD // power, period, jump1, jump2)
        self.upload("levels", levels)

        # The first window includes 2^exponent_start. Every GPU power then
        # represents the full exponent, even though its offset fits in a word.
        root_period = 2 * 3**(root_depth - 1)
        self.root_depth = root_depth
        self.max_root = root_period - 1
        self.windows = self.make_windows(1, pow(2, exponent_start, modulus), root_period)
        suffix_count = min(limit, self.period - 1) // root_period + 1
        factors = self.make_windows(root_period, WORD**2 % modulus, suffix_count)
        self.suffix = cp.empty((suffix_count, 2), dtype=cp.uint64)
        suffix_kernel(((suffix_count + BLOCK - 1) // BLOCK,), (BLOCK,),
                      (self.suffix, np.int32(suffix_count), factors))
        first_even = exponent_start & 1
        seed = pow(2, exponent_start + first_even, base)
        self.jobs = cp.asarray([[first_even, seed]], dtype=cp.uint64)
        for depth in range(1, root_depth):
            size = len(self.jobs)
            target = cp.empty((2 * size, 2), dtype=cp.uint64)
            self.expand(((size + BLOCK - 1) // BLOCK,), (BLOCK,),
                        (self.jobs, target, np.int32(size), np.int32(depth)))
            self.jobs = target
        # Each bit selects a ten-trit residue containing only zeros and ones.
        valid = np.zeros((3**10 + 31) // 32, dtype=np.uint32)
        for pattern in range(1 << 10):
            residue = int(format(pattern, "010b"), 3)
            valid[residue // 32] |= np.uint32(1 << (residue % 32))
        self.valid = cp.asarray(valid)
        self.results = cp.empty(CAPACITY, dtype=cp.uint64)
        self.count = cp.zeros(1, dtype=cp.uint32)

    def prepare_tree(self, blocks):
        self.tree_kernel = self.module.get_function("search_tree")
        last, offset = divmod(blocks * WORD - 1, self.period)
        assert last < 729
        words = last // 32 + 1
        self.upload("tree_words", np.array([words], dtype=np.uint32))
        self.upload("last_repeat", np.array([last], dtype=np.uint32))
        self.upload("last_offset", np.array([offset], dtype=np.uint64))
        self.upload("factors", np.array([j * WORD % self.base for j in range(729)], dtype=np.uint64))
        # A surviving low suffix ends in 1 and has seven binary choices.
        # Each lift splits j into three classes. Exactly two retain a valid trit.
        table = np.zeros((words, 128, 6561), dtype=np.uint32)
        rows = np.zeros(6561, dtype=np.uint32)
        k = (pow(2, self.period, self.modulus) - 1) // self.base
        high = np.arange(6561, dtype=np.int64)[:, None]
        for row in range(128):
            low = 1 + 3 * int(format(row, "07b"), 3)
            rows[low] = row * 6561
            step = low * k % 6561
            assert step % 3 == 1
            paths = np.zeros((6561, 1), dtype=np.int64)
            for depth in range(8):
                if 3**depth > last:
                    paths[((high + paths * step) // 3**depth) % 3 == 2] = last + 1
                    continue
                stride = 3**depth
                bad = 2 - ((high + paths * step) // stride) % 3
                paths = np.concatenate((paths + stride * (bad == 0),
                                        paths + stride * (1 + (bad != 2))), axis=1)
            h, branch = np.nonzero(paths <= last)
            j = paths[h, branch]
            bits = np.uint32(1) << (j.astype(np.uint32) % 32)
            np.bitwise_or.at(table[:, row, :], (j // 32, h), bits)
        self.upload("row_index", rows)
        self.tree = cp.asarray(table)
        self.pairs = cp.empty((CAPACITY, 2), dtype=cp.uint64)

    def tree_batches(self, position):
        batch = 4096
        while position < len(self.jobs):
            batch = min(batch, len(self.jobs) - position)
            tick = time.perf_counter()
            self.count.fill(0)
            self.tree_kernel(((batch + BLOCK - 1) // BLOCK,), (BLOCK,),
                             (self.jobs, np.int32(position), np.int32(batch), self.windows,
                              self.pairs, self.count, np.uint32(CAPACITY), self.suffix, self.tree))
            found = int(self.count.get()[0])
            if found > CAPACITY:
                if batch == 1:
                    raise RuntimeError("Single tree job exceeded candidate buffer")
                batch = max(1, batch // 2)
                continue
            offsets = [n + j * self.period for n, j in self.pairs[:found].get().tolist()]
            position += batch
            duration = max(time.perf_counter() - tick, 0.0001)
            batch = min(262144, max(128, int(batch * min(2, 0.18 / duration)) // 128 * 128))
            yield position, offsets


    def make_windows(self, stride, first_identity, limit):
        modulus = self.modulus
        windows = np.empty((4, 65536, 2), dtype=np.uint64)
        for i, window in enumerate(windows):
            x = first_identity if i == 0 else WORD**2 % modulus
            place = 1 << (16 * i)
            factor = pow(2, stride * place, modulus)
            count = min(len(window), (limit - 1) // place + 1)
            for j in range(count):
                window[j] = x & MASK, x >> 64
                x = x * factor % modulus
        return cp.asarray(windows)

    def upload(self, symbol, values):
        ptr = self.module.get_global(symbol)
        ptr.copy_from_host(values.ctypes.data, values.nbytes)

    def self_test(self):
        rng = random.Random(20261213)
        max_root = min(self.offset_limit, self.max_root)
        ns = list(range(min(180, max_root + 1))) + [max_root]
        ns += [rng.randrange(max_root + 1) for _ in range(8192)]
        gpu_ns = cp.asarray(ns, dtype=cp.uint64)
        out = cp.empty((len(ns), 2), dtype=cp.uint64)
        self.check_powers(((len(ns) + BLOCK - 1) // BLOCK,), (BLOCK,),
                          (gpu_ns, out, np.int32(len(ns)), self.windows))
        for n, (lo, hi) in zip(ns, out.get().tolist()):
            exponent = self.exponent_start + n
            if lo + (hi << 64) != powmod(2, exponent, self.modulus):
                raise RuntimeError(f"GPU modular exponentiation check failed at {exponent}")

        # A trace checks that the traversal finds every candidate in the low digits.
        limit = min(100_000, self.offset_limit)
        candidates = sorted(self.scan(limit, trace=True, progress=False))
        expected = []
        residue = pow(2, self.exponent_start, self.base)
        for n in range(limit + 1):
            if not contains_two(residue):
                expected.append(n)
            residue = residue * 2 % self.base
        if candidates != expected:
            raise RuntimeError("GPU traversal check failed")

    def scan(self, limit, *, trace=False, progress=True):
        if not 0 <= limit <= self.offset_limit:
            raise ValueError("scan exceeds the range prepared for this GPU block")
        position = 0
        size = len(self.jobs)
        batch_size = 4096
        candidates = []
        kernel = self.search_full if limit >= self.period - 1 else self.search
        start = last_report = time.perf_counter()
        while position < size:
            batch = min(batch_size, size - position)
            tick = time.perf_counter()
            self.count.fill(0)
            kernel(((batch + BLOCK - 1) // BLOCK,), (BLOCK,),
                   (self.jobs, np.int32(position), np.int32(batch), np.uint64(limit),
                    self.windows, self.results, self.count, np.uint32(CAPACITY),
                    np.int32(trace), self.suffix, self.valid))
            found = int(self.count.get()[0])
            if found > CAPACITY:
                if batch == 1:
                    raise RuntimeError("Candidate buffer overflow for a single job")
                batch_size = max(1, batch // 2)
                continue
            if found:
                candidates.extend(self.results[:found].get().tolist())
            position += batch
            now = time.perf_counter()
            # Keep jobs short on display GPUs, where Windows can time out a long kernel.
            duration = max(now - tick, 0.0001)
            batch_size = min(1048576, max(128, int(batch * min(2, 0.22 / duration)) // 128 * 128))
            if progress and now - last_report >= 8:
                print(f"  GPU search {position / size:.0%} complete ({now - start:.1f}s)",
                      flush=True)
                last_report = now
        return candidates


def filter_gpu_candidates(gpu, candidates):
    """Check trits 79 through 114 for candidates already cleared through trit 78."""
    if not candidates or gpu.modulus != 3**78:
        return candidates
    radix = 3**19
    modulus = radix**6
    start = gpu.exponent_start
    table = np.empty((16, 256, 6), dtype=np.uint32)
    for byte in range(16):
        factor = pow(2, 1 << (8 * byte), modulus)
        value = pow(2, start, modulus) if byte == 0 else 1
        for digit in range(256):
            remaining = value
            for limb in range(6):
                remaining, table[byte, digit, limb] = divmod(remaining, radix)
            value = value * factor % modulus
    windows = cp.asarray(table)
    kernel = gpu.module.get_function("filter_114")

    def flags(offsets):
        words = np.empty((len(offsets), 2), dtype=np.uint64)
        words[:, 0] = [offset & MASK for offset in offsets]
        words[:, 1] = [offset >> 64 for offset in offsets]
        device_offsets = cp.asarray(words)
        keep = cp.empty(len(offsets), dtype=cp.uint8)
        kernel(((len(offsets) + BLOCK - 1) // BLOCK,), (BLOCK,),
               (device_offsets, np.int32(len(offsets)), windows, keep))
        return keep.get()

    rng = random.Random(114)
    probes = [0, 2, 8, MASK, WORD, MAX_EXPONENT - start]
    probes.extend(rng.randrange(MAX_EXPONENT - start + 1) for _ in range(256))
    period = 2 * 3**77
    even_period = (-start) % period
    probes.extend(range(even_period, MAX_EXPONENT - start + 1, period))
    expected = [not contains_two(pow(2, start + n, modulus) // gpu.modulus) for n in probes]
    if flags(probes).tolist() != expected:
        raise RuntimeError("GPU higher-digit filter disagrees with CPU modular arithmetic")

    print(f"  Higher-digit GPU filter: checking {len(candidates):,} candidates through digit 114.",
          flush=True)
    survivors = []
    last_report = time.perf_counter()
    for position in range(0, len(candidates), 262144):
        offsets = candidates[position:position + 262144]
        survivors.extend(offset for offset, keep in zip(offsets, flags(offsets)) if keep)
        now = time.perf_counter()
        if now - last_report >= 5:
            print(f"  Higher-digit GPU filter: {position + len(offsets):,}/{len(candidates):,}",
                  flush=True)
            last_report = now
    print(f"  Higher-digit GPU filter: {len(survivors):,} candidates remain.", flush=True)
    return survivors


DEEP_CHUNK = 468
# At this ceiling the modulus itself occupies about 20 MB of raw integer
# data. Modular exponentiation also needs temporary storage.
MAX_DEEP_TRITS = 100_000_000


class DeepModulusLimit(Exception):
    pass


def check_modulus_size(digits):
    if digits > MAX_DEEP_TRITS:
        raise DeepModulusLimit(
            f"the next modulus needs {digits:,} ternary digits, "
            f"above the {MAX_DEEP_TRITS:,}-digit memory limit")


def deeper_digits_contain_two(exponent, modulus, digits, save=None):
    # Use a fixed-size quotient even as the exact modulus grows.
    while modulus.bit_length() <= exponent:
        check_modulus_size(digits + 1)
        next_digits = min(digits + DEEP_CHUNK, MAX_DEEP_TRITS)
        print(f"  CPU verification: exponent {exponent:,},"
              f" checking digits {digits + 1:,} through {next_digits:,}.", flush=True)
        wider_modulus = modulus * 3**(next_digits - digits)
        if contains_two(int(powmod(2, exponent, wider_modulus)) // modulus):
            return True
        modulus = wider_modulus
        digits = next_digits
        if save:
            save(digits)
    # The modulus now exceeds 2^exponent, so all digits have been checked.
    return False


def review_candidates(candidates, first, last, modulus, *, checkpoint=False):
    known = set()
    counterexamples = []
    deferred_count = 0
    extra_modulus = 3**117
    deep_modulus = 3**468
    deep_path = PROGRESS.with_suffix(".deep.json")
    saved = {}
    if checkpoint and deep_path.exists():
        try:
            saved = json.loads(deep_path.read_text(encoding="utf-8"))
            if (not isinstance(saved, dict) or saved.get("first") != first
                    or saved.get("last") != last
                    or type(saved.get("exponent")) is not int
                    or not first <= saved["exponent"] <= last
                    or type(saved.get("digits")) is not int
                    or saved["digits"] < 468
                    or (saved["digits"] != MAX_DEEP_TRITS
                        and (saved["digits"] - 468) % DEEP_CHUNK)):
                saved = {}
        except ValueError:
            print("  Deep-check checkpoint is unreadable. Rechecking its digits.", flush=True)
    total = len(candidates)
    print(f"  CPU verification: checking {total:,} GPU candidates.", flush=True)
    candidates.sort()
    last_report = time.perf_counter()
    for index, offset in enumerate(candidates, 1):
        if index % 16384 == 0:
            now = time.perf_counter()
            if now - last_report >= 5:
                print(f"  CPU verification: {index - 1:,}/{total:,} checked "
                      f"({(index - 1) / total:.1%}).", flush=True)
                last_report = now
        n = first + offset
        upper, low = divmod(int(powmod(2, n, extra_modulus)), modulus)
        if contains_two(low):
            raise RuntimeError(f"GPU handed back a false survivor at exponent {n}")
        # A single 2 anywhere in the expansion rules out this exponent.
        if contains_two(upper) or contains_two(pow(2, n, deep_modulus) // extra_modulus):
            continue
        digits = saved["digits"] if saved.get("exponent") == n else 468
        if digits > 468:
            print(f"  Resuming exponent {n:,} after digit {digits:,}.", flush=True)

        def save_deep(checked_digits):
            if n < saved.get("exponent", n):
                return
            state = dict(first=first, last=last, exponent=n, digits=checked_digits)
            write_checkpoint(deep_path, state)
            saved.update(state)

        try:
            if checkpoint and not saved:
                save_deep(digits)
            check_modulus_size(digits)
            initial_modulus = deep_modulus if digits == 468 else 3**digits
            has_two = deeper_digits_contain_two(n, initial_modulus, digits,
                                               save_deep if checkpoint else None)
        except DeepModulusLimit as error:
            exponent_text = str(n)
            candidate_id = hashlib.sha256(exponent_text.encode("ascii")).hexdigest()
            path = PROGRESS.with_name(f"deferred-{candidate_id}.json")
            write_checkpoint(path, dict(exponent=exponent_text, base=3,
                                        trailing_digits_verified=MAX_DEEP_TRITS,
                                        next_digit=MAX_DEEP_TRITS + 1,
                                        status="unresolved"))
            print(f"  Deferred exponent {n:,}: {error}.", flush=True)
            print(f"  Candidate saved to {path}. Continuing search.", flush=True)
            deferred_count += 1
            continue
        except (MemoryError, OverflowError):
            print(f"Search incomplete: insufficient memory to deepen the check for exponent {n:,}.",
                  flush=True)
            return 2
        if has_two:
            continue
        if n in KNOWN:
            known.add(n)
        else:
            counterexamples.append(n)
    if known != {n for n in KNOWN if first <= n <= last}:
        raise RuntimeError(f"GPU search missed a known exception; got {sorted(known)}")
    for n in sorted(known):
        print(f"Known exception: 2^{n}")
    if counterexamples:
        print(f"Counterexample: 2^{counterexamples[0]} has no digit 2 in base 3.")
        return 1
    if deferred_count:
        print(f"Finished scanning exponents {first:,} through {last:,}."
              f" Unresolved candidates: {deferred_count:,}.")
    else:
        print(f"Verified exponents {first:,} through {last:,} (inclusive). No counterexample found.")
    return 0


def parse_exponent(text):
    base = 16 if text.lower().lstrip("+-").startswith("0x") else 10
    return int(text, base)


# Inclusive reference exponent configured for tr* searches.
RECORD = 26_588_814_366_583_100_772_773


def block_count(text):
    text = text.strip().lower()
    if text.startswith("tr*"):
        from fractions import Fraction
        multiplier = Fraction(text[3:].strip())
        if multiplier <= 0:
            raise ValueError
        # Include exponent zero and round only after multiplying the bound.
        count = int(RECORD * multiplier) // WORD + 1
    else:
        count = int(text)
    if not 1 <= count <= WORD:
        raise ValueError
    return count


def prompt_blocks():
    print("Erdos ternary search  |  NVIDIA CUDA + inline PTX")
    print("New searches start at zero. One block covers 2^64 exponents.")
    print(f"tr*1 covers the configured bound {RECORD:,} in {block_count('tr*1')} blocks.")
    print("Enter a block count or a multiplier such as tr*2. Enter q to quit.")
    while True:
        try:
            reply = input("Blocks > ").strip()
            if reply.lower() == "q":
                return 0
            return block_count(reply)
        except (ValueError, ZeroDivisionError, OverflowError):
            print("Enter a positive whole block count or a positive tr* multiplier within 128 bits.")
        except EOFError:
            return 0


PROGRESS = Path(__file__).resolve().with_name("progress.json")


def write_checkpoint(path, state):
    # Publish only a fully flushed checkpoint. An interrupted write leaves
    # the preceding checkpoint available for the next launch.
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def save_progress(blocks, completed, survivors, elapsed, position=0, length=0, depth=0, digest=""):
    write_checkpoint(PROGRESS, dict(blocks=blocks, completed=completed, survivors=survivors,
                                  elapsed=elapsed, position=position, length=length, depth=depth,
                                  digest=digest))


def format_duration(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:,}h {minutes:02d}m {seconds:02d}s"


def report_deferred_candidates(first, last):
    candidates = []
    for path in PROGRESS.parent.glob("deferred-*.json"):
        state = json.loads(path.read_text(encoding="utf-8"))
        exponent = int(state["exponent"])
        if first <= exponent <= last and state["status"] == "unresolved":
            candidates.append((exponent, state["trailing_digits_verified"], state["next_digit"], path.name))
    if candidates:
        print(f"Unresolved candidates saved for follow-up: {len(candidates):,}")
        for exponent, digits, next_digit, filename in sorted(candidates):
            print(f"  Exponent {exponent:,} | {digits:,} digits checked"
                  f" | resume at digit {next_digit:,} | {filename}")
    return len(candidates)


def choose_search():
    if PROGRESS.exists():
        try:
            saved = json.loads(PROGRESS.read_text(encoding="utf-8"))
            blocks, done = saved["blocks"], saved["completed"]
            survivors, elapsed = saved["survivors"], saved["elapsed"]
            position, length, depth = saved["position"], saved["length"], saved["depth"]
            if not all(type(v) is int and v >= 0 for v in (position, length, depth)):
                raise ValueError
            if position and (depth not in (24, 26, 28) or position > 1 << (depth - 1)
                             or length % 16 or blocks - done < 2):
                raise ValueError
            if not position and (length or depth):
                raise ValueError
            if not (all(type(v) is int for v in (blocks, done, survivors))
                    and 0 <= done <= blocks <= WORD and blocks > 0
                    and 0 <= survivors <= done * WORD
                    and math.isfinite(elapsed) and elapsed >= 0):
                raise ValueError
        except (KeyError, ValueError, TypeError, OverflowError):
            print("Invalid progress.json. Starting a new search will replace it.")
        else:
            if done < blocks:
                print(f"Saved search: {done:,} of {blocks:,} blocks processed.")
                if position:
                    print(f"Shared tree saved at {position / (1 << (depth-1)):.1%}.")
                while True:
                    try:
                        reply = input(f"[R] Resume saved search, [N] New search, [Q] Quit > ").strip().lower()
                    except EOFError:
                        return None
                    if reply in ("r", "resume", "1"):
                        return blocks, done, survivors, elapsed, position, length, depth
                    if reply in ("n", "new", "2"):
                        print("Entering a new block count replaces the saved search. Q keeps it.")
                        break
                    if reply in ("q", "quit"):
                        return None
            else:
                print(f"Previous scan complete. All {blocks:,} blocks processed.")
                print(f"Total search time: {format_duration(elapsed)}")
                report_deferred_candidates(0, blocks * WORD - 1)
    count = prompt_blocks()
    if count:
        save_progress(count, 0, 0, 0.0)
        PROGRESS.with_suffix(".deep.json").unlink(missing_ok=True)
        return count, 0, 0, 0.0, 0, 0, 0


def interactive_search():
    import msvcrt
    # Windows releases this lock even when the console is closed mid-block.
    with PROGRESS.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Another search is using this folder. Close it before resuming.")
            return 2
        choice = choose_search()
        if not choice:
            return 0
        blocks, done, survivors, elapsed, position, length, depth = choice
        return run_search(0, blocks * WORD - 1, done, survivors, elapsed, checkpoint=True,
                          position=position, length=length, depth=depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="prompt for full blocks from zero")
    parser.add_argument("limit", type=parse_exponent, nargs="?",
                        help="inclusive last exponent, decimal or hex (default: start plus 2^64 - 1)")
    parser.add_argument("--start", type=parse_exponent, default=0,
                        help="inclusive first exponent, decimal or hex (default: 0)")
    args = parser.parse_args()
    if args.interactive:
        if args.start or args.limit is not None:
            parser.error("interactive mode takes its range from the prompt")
        try:
            return interactive_search()
        except OSError as error:
            print(f"Search stopped. Could not access progress files: {error}")
            return 2
    first = args.start
    last = args.limit if args.limit is not None else min(first + MASK, MAX_EXPONENT)
    if not 0 <= first <= last <= MAX_EXPONENT:
        parser.error(f"expected 0 <= start <= limit <= {MAX_EXPONENT}")
    return run_search(first, last)


def scan_group(gpu, count, checkpoint, state, save):
    gpu.prepare_tree(count)
    position, length = state
    candidates = []
    checksum = hashlib.sha256()
    journal = PROGRESS.with_suffix(".offsets")
    if length:
        with journal.open("rb") as file:
            data = file.read(length)
        checksum.update(data)
        if len(data) != length or checksum.hexdigest() != json.loads(PROGRESS.read_text())["digest"]:
            raise OSError("Candidate journal failed its checksum. Restart this search with N.")
        candidates = [int.from_bytes(data[i:i+16], "little") for i in range(0, length, 16)]
        del data
    saved = len(candidates)
    tick = time.perf_counter()
    for position, offsets in gpu.tree_batches(position):
        candidates.extend(offsets)
        now = time.perf_counter()
        if now - tick >= 6 or position == len(gpu.jobs):
            if checkpoint:
                with journal.open("r+b" if length else "wb") as file:
                    file.seek(length)
                    chunk = b"".join(n.to_bytes(16, "little") for n in candidates[saved:])
                    file.write(chunk)
                    checksum.update(chunk)
                    file.flush()
                    os.fsync(file.fileno())
                    length = file.tell()
                save(position, length, checksum.hexdigest())
                saved = len(candidates)
            print(f"  Shared tree {position / len(gpu.jobs):.1%}" +
                  (" saved" if checkpoint else ""), flush=True)
            tick = now
    return candidates


def run_search(first, last, done=0, survivor_count=0, prior_time=0.0, checkpoint=False,
               position=0, length=0, depth=0):
    blocks = (last - first) // WORD + 1
    started = time.perf_counter()
    while done < blocks:
        start = first + done * WORD
        # Bound the candidate buffer and journal size by using at most 729 repeats.
        count = max(1, min(106, (last - start + 1) // WORD))
        end = min(start + count * WORD - 1, last)
        print(f"Blocks {done+1:,} through {done+count:,} of {blocks:,}", flush=True)
        limit = min(MASK, end - start)
        gpu = GpuSearch(limit, exponent_start=start, root_depth=depth or None)
        gpu.self_test()

        def save(offset, size, digest):
            elapsed = prior_time + (time.perf_counter() - started)
            save_progress(blocks, done, survivor_count, elapsed, offset, size, gpu.root_depth, digest)

        if count == 1:
            candidates = gpu.scan(limit)
        else:
            candidates = scan_group(gpu, count, checkpoint, (position, length), save)
        candidates = filter_gpu_candidates(gpu, candidates)
        status = review_candidates(candidates, start, end, gpu.modulus, checkpoint=checkpoint)
        if status:
            return status
        survivor_count += len(candidates)
        del gpu
        done += count
        position = length = depth = 0
        elapsed = prior_time + (time.perf_counter() - started)
        if checkpoint:
            save_progress(blocks, done, survivor_count, elapsed)
            PROGRESS.with_suffix(".deep.json").unlink(missing_ok=True)
            PROGRESS.with_suffix(".offsets").unlink(missing_ok=True)
        print(f"  Processed {done:,}/{blocks:,} blocks in {elapsed:.1f}s.", flush=True)
    print(f"Search complete. Total search time: {format_duration(elapsed)}")
    print(f"GPU survivors checked on CPU: {survivor_count:,}.")
    return 3 if report_deferred_candidates(first, last) else 0


if __name__ == "__main__":
    raise SystemExit(main())
