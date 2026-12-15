"""Compare the GPU shared-tree kernel with a CPU progression on sampled roots."""
import hashlib
import json
from pathlib import Path
import random
import runpy

source = Path(__file__).resolve().parents[1]
app = runpy.run_path(str(source / "erdos-ternary-gpu.py"))
word = app["WORD"]
rng = random.Random(406)
for first_block, count in ((0, 106), (2862, 21)):
    first = first_block * word
    gpu = app["GpuSearch"](word - 1, root_depth=28, exponent_start=first)
    indices = rng.sample(range(len(gpu.jobs)), 4)
    gpu.jobs = app["cp"].ascontiguousarray(gpu.jobs[app["cp"].asarray(indices)])
    gpu.prepare_tree(count)
    actual = sorted(offset for _, batch in gpu.tree_batches(0) for offset in batch)
    roots = gpu.jobs.get().tolist()
    root_period = 2 * 3**(gpu.root_depth - 1)
    # Independent CPU enumeration: walk every exponent in the selected root
    # classes through one low period, without the GPU branch masks.
    expected = []
    jump = pow(2, root_period, gpu.base)
    wide_jump = pow(2, gpu.period, gpu.modulus)
    for root, _ in roots:
        low = pow(2, first + root, gpu.base)
        for offset in range(root, gpu.period, root_period):
            if not app["contains_two"](low):
                residue = pow(2, first + offset, gpu.modulus)
                for candidate in range(offset, count * word, gpu.period):
                    if not app["contains_two"](residue // gpu.base):
                        expected.append(candidate)
                    residue = residue * wide_jump % gpu.modulus
            low = low * jump % gpu.base
    assert sorted(expected) == actual, (first_block, count, len(expected), len(actual))
    row = dict(first_block=first_block, group_blocks=count, root_indices=indices,
               root_offsets=[str(root) for root,_ in roots], matched_candidates=len(actual),
               sha256=hashlib.sha256(b"".join(x.to_bytes(16,"little") for x in actual)).hexdigest())
    print(json.dumps(row), flush=True)
    del gpu
    app["cp"].get_default_memory_pool().free_all_blocks()
