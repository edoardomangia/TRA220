_...WIP_
![phi 16^3](output/phi_16x16x16_10000.png)
![phi 32^3](output/phi_32x32x32_10000.png)
![phi 64^3](output/phi_64x64x64_10000.png)
![phi 128^3](output/phi_128x128x128_10000.png)

# Poisson Solver (Python / CuPy / C++ CUDA)

The idea is to benchmark and compare a 3D Poisson solver implemented in:
- Python with NumPy: the reference implementation, CPU only.
- Python with CuPy: a port of the above, same Jacobi-like sweep with a fused kernel in CuPy for GPU workload.
- CUDA C++: the actual solver that's worked on the most, with the logic ported from the reference NumPy code.

The solver tackles a finite-volume discretization of the Poisson equation on a unit cube with:
- Dirichlet boundary on the west face (ϕ = 2).
- Neumann boundaries elsewhere.
- A point source at the domain center.

Outputs from all implementations are written to the `output/` directory for
cross-checks and plotting. The SLURM scripts in the repo clean `output/` at
startup, so each run starts with a fresh output directory.

## Build and run the CUDA C++ solver

From the repo root:
```bash
cmake -S . -B build
cmake --build build

# run: build/run ni nj nk [nIter] [type]
# type: half (default), float/float32, or double
build/run 32 32 32 200 float
```

Outputs:
- `output/phi_cpp.bin` (raw field, dtype depends on `type`)
- `output/phi.vti` (VTK image for visualization)

Run from the repo root so outputs land in `output/`. 

## MPI multi-GPU runs (single binary)

The `build/run` executable is MPI-aware. Launch with 1 rank for single-GPU,
or multiple ranks for multi-GPU domain decomposition (i-direction).

Examples:
```bash
# 1 GPU (single rank)
srun --ntasks=1 --gpus=1 build/run 64 64 64 200 float

# 2 GPUs on one node (2 ranks)
srun --ntasks=2 --gpus-per-task=1 build/run 128 128 128 200 float

# 2 GPUs across 2 nodes (1 GPU per node)
srun --nodes=2 --ntasks=2 --gpus-per-task=1 build/run 128 128 128 200 float
```

Outputs:
- Single rank: `output/phi_cpp.bin` and `output/phi.vti`
- Multi-rank: `output/phi_cpp_rank{rank}.bin` per rank

Note: the MPI halo exchange assumes CUDA-aware MPI (device pointers in MPI calls).

## SLURM scripts and profiling outputs

Scripts:
- `1gpu1node.sh`: single GPU, single node.
- `2gpus1node.sh`: 2 GPUs on one node.
- `2gpus2nodes.sh`: 2 GPUs across two nodes (1 GPU per node).

These scripts also:
- Log `nvidia-smi` telemetry to `output/*.csv`.
- Enable UCX profiling (`output/ucx_*.prof` and decoded `output/ucx_*.txt`).
- Preload a PMPI profiler that logs MPI message sizes to
  `output/mpi_profile_*_rank*.csv`.
- Write the SLURM job stdout/stderr to `output/*.out`.

`stats.py` reads the GPU CSVs and MPI profile CSVs and writes:
- `output/mpi_profile_summary.csv` (per-rank totals of bytes/messages)
- `output/mpi_profile_ops.csv` (per-rank totals by MPI op and direction)

## Python and CuPy solvers

```bash
python ref_NumPy.py    # writes output/phi_py.bin
python ref_CuPy.py     # writes output/phi_cupy.bin
```

Both accept `--ni/--nj/--nk` and `--niter` flags (see scripts for full args).

## Batch benchmarks (`test.py`)

`test.py` launches batch runs of all three solvers and compares outputs.

Defaults:
- Grid sizes: 16^3, 32^3, 64^3
- Iterations: 100, 200, 300
- C++ types: half, float, double

Run and log a batch:
```bash
python test.py --write-log --tag sample-batch --notes "The sun is up"
```

Behavior:
- Runs Python (`ref_NumPy.py`), CuPy (`ref_CuPy.py`), and C++ (`build/run`) for each case.
- Measures wall-clock runtime.
- Computes accuracy vs Python reference (max abs, L2, relative L2) and residual norms (L1, L2, max).
- Appends one JSONL record to `output/benchmarks.jsonl` if `--write-log` is set (includes host/CPU/GPU info and all batch cases).

Key CLI flags:
- `--run-py`, `--run-cupy`, `--run-cpp`: command strings to execute.
- `--cpp-type`, `--niter`, `--nijk`, `--ni/--nj/--nk`: present but overridden by batch defaults; adjust `GRID_SIZES`, `NITER_VALUES`, `CPP_TYPES` in `test.py` to change batches.
- `--write-log`, `--tag`, `--notes`, `--log-path`: logging controls.

## Plotting benchmarks

`plot.py` reads `output/benchmarks.jsonl` and emits two plots per log entry:
- `*_runtime_vs_niter.png`
- `*_accuracy_vs_niter.png`

```bash
python plot.py --log-path output/benchmarks.jsonl --outdir output/plots
```

Each log entry produces its own pair of plots (tag is used in filenames).
