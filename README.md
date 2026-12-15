# A GPU computation for Erdős Problem 406 through 53,181,963,164,504,637,308,927

Author **Zim**, age 10. OpenAI Codex assisted with algorithm design, implementation, testing, and writing. Models used included GPT-6.2-sol and GPT-6.3-astra.

TreeSearch reports a completed computation over the inclusive exponent interval [0, 53,181,963,164,504,637,308,927]. Within that range the only observed powers of two whose base-three expansions omit 2 are 1, 4, and 256. The final checkpoint records 2,883 completed blocks of 2^64 exponents each, 26,990,270 candidates checked on the CPU, and 12,828.84 seconds of accumulated search time. The local run used an NVIDIA GeForce RTX 5060 Ti and left no deferred candidate files. The full run awaits independent replication.

A second run with TreeSearch covered all 2,883 blocks and reported zero counterexamples and zero unresolved candidates. Its checkpoint records 311 CPU candidate checks and 12,791.01 seconds of accumulated search time (3 h 33 m 11 s). This is a full-range reproduction using the same implementation. Independent replication is pending.

Erdős Problem 406 asks whether only finitely many powers of two omit the digit 2 in base three. The stronger conjecture tested here says that the only exceptions are (1=2^0), (4=2^2), and (256=2^8). The general conjecture remains open.

## Coverage and method

For each k ≥ 1, the multiplicative order of 2 modulo 3^k is 2·3^(k−1). This follows by starting with 2² = 1 + 3 and cubing successively. If a class of exponents modulo that period yields a digit 2, every member of that class has a 2 within those k trailing digits.

The CUDA implementation uses this fact to enumerate residue classes with only 0 and 1 in their low ternary digits. Each lift adds one digit and admits exactly two of the three children. The shared-tree path reuses the low-39-digit classes across up to 106 blocks. For each repeat of the low-digit period, the higher limb advances by a modular addition. The branch table and higher-digit checks eliminate classes and individual exponents containing a 2. The CPU checks remaining candidates with exact modular exponentiation and extends the modulus for unresolved cases. A candidate still unresolved at the configured ceiling is written to a separate file and listed at completion.

For a zero-based search, block b covers [b·2^64, (b+1)·2^64−1]. The reported endpoint is 2,883·2^64−1.

## Reproduce

Use Python with NumPy and CUDA-compatible CuPy, an NVIDIA GPU and driver, and optionally gmpy2 to accelerate CPU verification. Keep the CUDA and Python files together. Run in a fresh directory with a copy of those two files to keep previous checkpoints and deferred candidates separate.

The packaged smoke test ran on Windows with Python 3.13.13, NumPy 2.4.4, CuPy 14.2.0, and gmpy2 2.3.0. It used CUDA runtime 13.2 and NVIDIA driver 610.88 on an RTX 5060 Ti with approximately 16 GiB of VRAM. Install the [CuPy distribution that matches your CUDA setup](https://docs.cupy.dev/en/stable/install.html). The runner uses NVRTC to compile the CUDA source. A GPU with less free memory may use a smaller search configuration and take longer.

Full run:

    python -B erdos-ternary-gpu.py 53181963164504637308927

Extension beyond the publicly reported bound in Per Ullberg's revised preprint:

    python -B erdos-ternary-gpu.py --start 26589714926769285282514 53181963164504637308927

For a short smoke test:

    python -B erdos-ternary-gpu.py 1000

Expected smoke-test exceptions are exponents 0, 2, and 8. For the extension there are no expected exceptions. Record the source hashes, environment, exact command, console output, and deferred files. A clean completed run exits 0. A completed scan with deferred candidates exits 3 and lists them.

## Evidence and scope

### Random block sampling

Run `python -B random-blocks.py` and enter a count from 1 to 2,883. By default, sampling is without replacement across the reported run's 2,883 blocks, indexed 0 through 2,882. For each selected block `b`, TreeSearch checks the inclusive interval from `b * 2^64` through `(b + 1) * 2^64 - 1` using the existing GPU and CPU verification code. The default sampling range ends at exponent 53,181,963,164,504,637,308,927. The optional bounds explicitly select a different interval.

To repeat a sample, use its seed, block bounds, and count. For example:

    python -B random-blocks.py --blocks 5 --seed 42 --first-block 0 --last-block 2882

Each run writes a manifest under `random-runs/` containing the seed, exact sampled block numbers, and results saved as blocks finish. The manifest records block numbers as decimal strings to preserve their exact values, even in JSON tools that use floating-point numbers. Deferred candidates are saved in the same run directory. Sampled blocks provide evidence only for those intervals. They do not extend a continuous verified prefix.

Each newly processed block also has a `block-<index>.log` with the exact inclusive interval, UTC timestamps, GPU and CPU verification output, and exit code. The manifest links each completed block to its log and records SHA-256 hashes of the log and three source files. An interrupted log can be present without a completed manifest entry. Enter 2,883 to produce a fresh transcript for every block of the original range in random order. This is a new run and can take many hours. The original checkpoint cannot recover the historical per-block output.

### Run evidence

| File | What it records |
|---|---|
| `progress.json` | Final 2,883-block checkpoint from the original run. |
| `verification/second-run-checkpoint.json` | Final 2,883-block checkpoint from the second TreeSearch run. |
| `verification/smoke-test.txt` | Fresh GPU smoke-test output and environment information from the packaged source. |
| `verification/Scaling.csv` and the three JSON benchmark summaries | Earlier two- and four-block tests, including the matching survivor hash for the four-block comparison. |
| `verification/HigherDigitBenchmarks.csv` | Earlier timings and survivor counts for the extra GPU digit filter. |
| `verification/per-block-transcript-test/` | A fresh full-block transcript and its checksum-linked run manifest from the original 2,883-block interval. |
| `verification/version-comparison.json` | Old and updated GPU and CPU paths on two random single blocks. All 509,833 additional GPU rejections were also checked with exact CPU arithmetic. |
| `verification/audit-group-roots.py` and `verification/group-root-audit.txt` | A comparison of the shared-tree GPU kernel with independent CPU enumeration on four sampled root classes each for the 106-block and 21-block configurations. |

The short tests and benchmarks cover their stated intervals. The historical full run is represented by its final checkpoint and awaits independent replication. Exit code 0 marks a finished scan with zero deferred candidates. Exit code 1 reports a counterexample, 2 an incomplete check, and 3 a finished scan with unresolved candidates.

The 26,990,270 CPU checks are a mixed-version total. The saved progress after the first 106 blocks recorded 26,989,973 checks before the 114-digit GPU filter was introduced. The final checkpoint records 297 additional checks across the later blocks. Before the extra pass, candidates went to the CPU after 78 digits. With the extra pass enabled, they went to the CPU after 114 digits.

The interactive `tr*` shortcut intentionally retains the reference used to configure the historical run, (3^{47}+3^{27}-1=26,588,814,366,583,100,772,773). It is the v1 bound of Ullberg's preprint. The literature comparison and the extension-only command above use the revised bound, (3^{47}+2·3^{37}). The reported endpoint follows directly from the 2,883 completed blocks.

The archived files named `random-block-smoke-*` came from an earlier sampler whose default covered the full unsigned 128-bit space. That sampled block lies outside the historical run. The block 2,619 log in `verification/per-block-transcript-test/` demonstrates the current default inside the historical interval.

The group-root audit exercises GPU reads across the multiword table, including the final 21-block group's boundaries. It checks only the sampled root classes. A stronger test would run blocks 0 through 105 as one shared group and again through the single-block path, then compare hashes of all sorted 78-digit survivors. The full 106-block comparison and a logged rerun of the complete extension are pending.

The bundle includes both final checkpoints and the current source snapshot. The checkpoints summarize the runs and lack complete per-block logs and exact source hashes. The original run used multiple revisions during development. For the second run, completion and counts are recorded in the checkpoint, and zero unresolved candidates is the operator's report, consistent with the absence of deferred files when the checkpoint was collected. See SHA256SUMS.txt for fingerprints of the included files.

From the extracted package directory, use `sha256sum -c SHA256SUMS.txt` on systems with GNU coreutils. On Windows, use `Get-FileHash -Algorithm SHA256` on an individual file and compare its digest to the corresponding line. Source code is supplied under the MIT license in `LICENSE`.

- [Erdős Problem 406](https://www.erdosproblems.com/406)
- [Per Ullberg, revised preprint, aiXiv:2612.01791v3](https://aixiv.online/abs/2612.01791), reporting a bound of 26,589,714,926,769,285,282,513.
