# MBF9 Random Generator - GPU Accelerated

High-performance GPU-accelerated generator for random Monotone Boolean Functions (MBFs) with 9 variables (512-bit).

## Quick Start

```bash
# Build
./make_gen_pool_pipelined.sh

# Generate ~2,850 MBF9s in ~13.5 seconds
./generate_mbf7_pool_pipelined output.bin 50 8

# Read results
./make_read_mbf9.sh
./read_mbf9 output.bin
```

## Performance

- **Current (line scan, 2026-12-07):** 293 MBF9/sec on a GTX 1660 SUPER (exact MBF7 pool, see Statistical Uniformity)
- **Previous (Optimized Pipelined v5):** 239 MBF9/sec on an RTX 5060 Ti, about 150/sec on a GTX 1660 SUPER (slightly biased, see below)
- **Previous (Pipelined v4):** 18.56 MBF9/sec
- **CPU (baremetal):** 2.86 MBF9/sec
- **Speedup vs CPU:** 83.6x

## Architecture

The generator uses a three-level hierarchical construction:

1. **MBF6 → MBF7** (64-bit → 128-bit)
   - GPU scans a fixed ~843M cells of the shuffled MBF6 list and keeps every comparable pair: ~66.4M MBF7s per batch (99% of the pool)
   - GPU shuffle every iteration for uniform distribution

2. **MBF7 → MBF8** (128-bit → 256-bit)
   - CPU processes MBF7 pool in parallel (8 threads)
   - ~636K MBF8s per batch
   - Diagonal MBF7s (f,f) added by exact Poisson thinning before pairing

3. **MBF8 → MBF9** (256-bit → 512-bit)
   - Sequential pairing with monotonicity checks
   - ~57 MBF9s per batch (average)

### Pipelined Design

The final optimized version uses a pipeline architecture with GPU shuffle:

```
GPU Thread:  [Shuffle] → [Gen Pool N] ────> [Shuffle] → [Gen Pool N+1] ────>
                            │                               │
                            v                               v
CPU Threads:           [Process Pool N]              [Process Pool N+1]
                            │                               │
                            v                               v
                     [Diag. Comp.]                    [Diag. Comp.]
```

**Key optimizations:**
- GPU shuffles funclists before each batch for better randomness
- 1GB MBF7 pool (~67M entries) generated on GPU
- While GPU generates batch N+1, 8 CPU threads process batch N
- Diagonal pair compensation fixes statistical bias
- Overlapped execution eliminates CPU bottleneck
- Funclists cached to disk (~60MB, loads in 0.01s)

## Build

### Prerequisites
- CUDA Toolkit (12.0+)
- GCC 11
- Boost multiprecision library

```bash
# Install dependencies (Ubuntu)
sudo apt update
sudo apt install libboost-all-dev gcc-11 g++-11 nvidia-cuda-toolkit

# Build pipelined version (optimal)
chmod +x make_gen_pool_pipelined.sh
./make_gen_pool_pipelined.sh

# Build reader utility
chmod +x make_read_mbf9.sh
./make_read_mbf9.sh
```

## Usage

### Generate MBF9s

```bash
./generate_mbf7_pool_pipelined <output_file> <iterations> <cpu_threads>
```

**Parameters:**
- `output_file`: Binary output file path
- `iterations`: Number of batches to generate
- `cpu_threads`: Number of CPU processing threads (recommended: 8)

**Note:** GPU max attempts is hardcoded to 50 (optimal value).

**Example:**
```bash
# Generate 50 batches (~2,850 MBF9s) in ~13.5 seconds
./generate_mbf7_pool_pipelined output.bin 50 8
```

### Read Results

```bash
./read_mbf9 output.bin
```

Displays MBF9 values in decimal format using Boost multiprecision.

## Configuration

### GPU Attempt Limit (Hardcoded)

The GPU max attempts is set to **50** (hardcoded) based on extensive testing:
- Failure rate: ~1.65% (broken entries)
- ~636K MBF8s per batch
- ~57 MBF9s per batch average
- Optimal balance of speed and results

### CPU Threads

Recommended: **8 threads** for typical multi-core systems.

CPU processing takes ~1.3s per batch (vs GPU's 11.7s), so it's fully overlapped and not a bottleneck.

## Output Format

Binary format: Each MBF9 is 64 bytes (512 bits) written sequentially.

```
[MBF9_1: 64 bytes][MBF9_2: 64 bytes][MBF9_3: 64 bytes]...
```

Native format (little-endian):
- 8 × uint64_t values
- d[0] = lowest 64 bits, d[7] = highest 64 bits

## Technical Details

### Memory Usage

- **GPU:** 1GB MBF7 pool + ~60MB MBF6 function lists + overhead = ~1.2GB VRAM
- **CPU:** 2GB (double-buffered 1GB pools for ping-pong) + ~60MB funclists cache
- **Disk:** ~60MB funclists cache file (funclists6.cache)

### Generation Rates

- **MBF7→MBF8:** ~105:1 (636K MBF8s from 67M MBF7s)
- **MBF8→MBF9:** ~11,167:1 (57 MBF9s from 636K MBF8s)
- **Overall:** ~1,175,000 MBF7s needed per MBF9

### Statistical Uniformity

**Exact MBF7 pool (line scan, 2026-12-07):**
- Each warp scans segments of cells (s1 + i, s2 + i) of the shuffled MBF6 list, 32 adjacent cells per step (coalesced reads).
  The number of cells per batch is fixed in advance and the cells are chosen without looking at their contents.
- Every comparable pair with f1 != f2 is kept, in either orientation. Since the list is uniformly shuffled, every ordered pair
  of distinct functions has the same expected count, so every strict MBF7 (low < high) is equally likely.
- Diagonals (f,f) are discarded on the GPU. On the CPU, Poisson(lambda = -n ln(1 - N6/D7)) overwrites at random slots of the n strict
  entries make each slot diagonal with probability exactly N6/D7, with f uniform. Measured: 0.9993 +/- 0.003 of target over 520 batches.
- Unused pool slots (about 1%) keep the (2,2) sentinel and are skipped.

**Why the previous kernel was replaced:** it walked (r1+1, r2+1) until it found a comparable pair. Two biases:
- Diagonals were reached only from an r1 == r2 start: about 8.6 per batch instead of about 214 (25x under, not 2x as assumed).
  The old compensation added about 105, leaving diagonals about 47% under-represented.
- A slot landed on (a,b) only after the pairs before it failed, and those failures depend slightly on a and b
  (the rest of the shuffled list excludes them). Simulated one level down: up to 1.4% bias at N=168, 0.08% at N=7581;
  extrapolated to N6 about 1e-6. The line scan has neither problem (simulated flat at both levels).
- Files generated before 2026-12-07 carry these (tiny) biases.

**GPU Shuffle:**
- Thrust shuffle on GPU before each batch
- Different random permutation every iteration
- Exactness of the line scan relies on this permutation being uniform

**Bidirectional MBF8 Comparison:**
- MBF8→MBF9 checks both (f81, f82) and (f82, f81) orderings
- Prevents missing valid MBF9s from order-dependent comparisons
- Approximately doubles the chance of finding valid pairs

## Version History

### v1: Direct GPU Implementation
- Single-thread processing on GPU
- Result: Too slow (12.67s per batch)

### v2: CPU Processing
- GPU generates pool, CPU processes
- Result: 16.7 MBF9/sec (baseline)

### v3: Multi-threaded CPU
- Parallel CPU processing (8 threads)
- Result: Marginal improvement

### v4: Pipelined
- Overlapped GPU generation + CPU processing
- Double-buffered ping-pong architecture
- Result: 18.56 MBF9/sec

### v5: Optimized with Statistical Uniformity (Current)
- **GPU shuffle every iteration** (Thrust parallel shuffle)
- **Funclists caching** to disk (~60MB, 0.01s load time)
- **Diagonal pair compensation** for uniform distribution
- **Improved GPU search** (1.65% failure rate vs 5%)
- **Hardcoded optimal parameters** (50 max attempts)
- **Result: 239 MBF9/sec (12.8x improvement)** ✓

## Benchmarking

Run benchmark with different iteration counts:

```bash
# Quick test (10 batches, ~570 MBF9s, ~3 seconds)
./generate_mbf7_pool_pipelined test_small.bin 10 8

# Medium test (50 batches, ~2,850 MBF9s, ~13.5 seconds)
./generate_mbf7_pool_pipelined test_medium.bin 50 8

# Large test (1000 batches, ~57,000 MBF9s, ~4.5 minutes)
./generate_mbf7_pool_pipelined test_large.bin 1000 8
```

**Expected Performance (50 iterations):**
- Total time: ~13.5s
- Setup time: ~1.6s (includes CUDA init)
- Pipeline time: ~11.9s
- Total MBF9s: ~2,850
- Throughput: ~239 MBF9/sec

**First Run vs Subsequent Runs:**
- First run: Generates funclists (~10-15s), saves cache file
- Subsequent runs: Loads from cache in ~0.01s
- Cache file: `funclists6.cache` (~60MB in working directory)

## Hardware Tested

- **GPU:** NVIDIA GeForce RTX 5060 Ti (16GB VRAM, Blackwell architecture, sm_89)
- **CPU:** Multi-core system (16+ threads)
- **OS:** Ubuntu 24.04

## License

See project license file.

## Authors

GPU acceleration and optimization work.
