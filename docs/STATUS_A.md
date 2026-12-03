# Role A — Federico: progress update

**Last updated:** 2026-12-03  
**Working branch:** `a/A1-colab-environment` (based on `setup/roadmap`)  
**Status:** environment setup validated; first real-data run not started.

## Completed

- Set up the working environment in Google Colab with a Tesla T4 GPU.
- Verified runtime: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0.
- Built `diff-gaussian-rasterization` successfully after adding the missing `<cstdint>` include and the required fixed-width integer declarations in `rasterizer_impl.h`.
- Built `simple-knn` successfully.
- Passed the CUDA smoke test: imported the rasterizer and ran the `simple_knn` CUDA operation.
- Ran `pytest -q`; the notebook cell returned exit code 0.
- Prepared notebook `00_setup_colab_splatpose.ipynb` to reproduce the Colab setup and capture the runtime environment.
- Mounted the shared Drive and created/checked the agreed root structure under `SPLATPOSE_ROOT`.

## Code and pipeline inspection

- Inspected the entry-point scripts `train_and_pose_est.py`, `train_and_render.py`, and `pose_estimation.py`.
- Confirmed the first script trains Gaussian Splatting and then runs pose estimation.
- Confirmed the second script trains Gaussian Splatting, renders, and proceeds to anomaly-detection evaluation.
- Identified that the scripts' defaults are not yet aligned with the first target run: the default class is `01Gorilla`, while the project target classes include `02Unicorn`; data paths are partly relative to the working directory; and pose estimation currently defaults to `MAD-Sim/`.
- The AST inspection found that the two training entry points are largely top-level scripts, while `pose_estimation.py` exposes `main_pose_estimation` and `evaluate_pose_estimation`.

## Pending / blockers

- The shared Drive check did not find `data/MAD-Sim/` or `data/loftr/indoor_ds_new.ckpt` at the agreed locations.
- The environment snapshot was generated locally in the Colab workspace under `envs/`; it has not yet been copied to the shared Drive.
- No end-to-end training or pose-estimation run has been performed on `02Unicorn`.
- The first real-data run depends on the MAD-Sim dataset and LoFTR checkpoint being made available by Role B (Marco).

## Next steps

1. Copy the environment snapshot to the shared Drive (without committing runtime-specific files unless the team agrees they belong in the repository).
2. Align the run paths with `docs/DATA_CONTRACT.md` and make the target class explicit (`02Unicorn`).
3. Review the exact configuration and dependencies needed by the selected entry point before launching training.
4. Once Role B supplies the dataset and checkpoint, verify their paths and run the first controlled `02Unicorn` experiment.
5. Record the command, configuration, logs, and artifact locations so the run is reproducible.

## Notes

- This update records environment validation and code inspection only; it does **not** claim that the SplatPose end-to-end pipeline has been reproduced.
- Large datasets, checkpoints, splats, rendered images, and other generated artifacts must remain on the shared Drive, not in Git.
