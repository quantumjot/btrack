# `btrack` C++ vs. Rust A/B Benchmark (CTC + `traccuracy`)

This directory contains a self-contained harness to A/B test the legacy C++ implementation (`main`) against the Rust port (`rust-port`) on Cell Tracking Challenge (CTC) datasets using [`traccuracy`](https://github.com/live-image-tracking-tools/traccuracy).

## 1. Set Up Isolated Environments

Keep the two implementations in separate worktrees and virtual environments so `ctypes`/`cvxopt` (`main`) and `_btrack_core`/`microlp` (`rust-port`) never collide:

```bash
# 1) Create a worktree for the C++ baseline on `main`
git worktree add ../btrack-cpp main

# 2) Build & install the C++ baseline into its own virtualenv (`venv-cpp`)
python -m venv ../venv-cpp
../venv-cpp/bin/pip install -e ../btrack-cpp

# 3) Install `traccuracy` in your Rust environment (or a dedicated eval env)
pip install traccuracy
```

## 2. Download CTC Training Datasets

Download and unzip any subset of the recommended CTC training panel into a common directory (e.g. `~/ctc_data/`):
- `Fluo-N2DH-SIM+` (2D synthetic nuclei, dense mitoses)
- `Fluo-N2DL-HeLa` (2D real crowded HeLa nuclei)
- `DIC-C2DH-HeLa` (2D challenging morphology/occlusions)
- `Fluo-N3DH-SIM+` (3D+T synthetic nuclei)

Expected layout:
```text
~/ctc_data/
├── Fluo-N2DH-SIM+/
│   ├── 01/
│   ├── 01_ST/SEG/
│   ├── 01_GT/TRA/man_track.txt
│   └── ...
```

## 3. Run the A/B Benchmark

```bash
python benchmarks/run_ab.py \
  --datasets-dir ~/ctc_data \
  --cpp-python ../venv-cpp/bin/python \
  --rust-python $(which python) \
  --legacy-config ~/Library/Caches/btrack-examples/examples/cell_config.json \
  --new-config btrack/configs/cell_config.json \
  --out-dir benchmark_results \
  --check-permutation
```

This runs:
- **Arm A (`A_cpp_legacy`)**: C++ (`main`) + legacy `cell_config.json`
- **Arm B (`B_rust_legacy`)**: Rust (`rust-port`) + legacy `cell_config.json` *(isolates engine/solver changes)*
- **Arm C (`C_rust_new`)**: Rust (`rust-port`) + new bundled `cell_config.json` *(full new default)*
- **Optional Arm D (`D_rust_visual`)**: Pass `--visual-features area,mean_intensity,eccentricity` to include vMF visual features.

Results are written to `benchmark_results/results.md` and `benchmark_results/results.csv`.
