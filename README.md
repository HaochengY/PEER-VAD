# PEER-VAD: Prior-enhanced Event Refinement for Video Anomaly Detection

Official research code for **ACM Multimedia 2026 (MM '26)**.

**[ACM paper](https://dl.acm.org/doi/10.1145/3767308.3835130)** · **[DOI](https://doi.org/10.1145/3767308.3835130)** · **[Citation](CITATION.bib)**

Haocheng Yang, Mingjie Sun, Yupei Wu, and Eng Gee Lim.
*Proceedings of the 34th ACM International Conference on Multimedia*, pp. 13107–13116.

## News

- **2026-11-09:** The paper became available online in the ACM Digital Library.
- **2026-12-08:** English source text, portable path configuration, and verified publication/citation information.
- **2026-07:** PEER-VAD was accepted at ACM Multimedia 2026.

The online date is verified against the [official Crossref record](https://api.crossref.org/works/10.1145/3767308.3835130). Crossref separately lists 2026-11-10 as the print publication date.

## Overview

PEER-VAD is a training-free refinement framework for video anomaly detection. The paper describes **Prior-Based Propagation Module (PBPM)** and **Event-Based Aggregation Module (EBAM)**: prior-guided temporal propagation followed by event aggregation using visual and temporal evidence.

The source retains development names such as MMG and EMR. This is a **research code snapshot**, rather than a fully verified reproduction package for every experiment. See the [reproducibility checklist and code review](docs/REPRODUCIBILITY.md) for missing assets, interface issues, and experiment coverage.

## Repository layout

| Path | Purpose |
| --- | --- |
| `generate_ar_based_mem.py` | Sample baseline predictions and build input anchor memories. |
| `run.py`, `run.sh` | Modular video-processing entry point and combined launcher. |
| `paths.py`, `.env.example` | Shared environment-based path configuration. |
| `model/` | Detection, expert decisions, propagation, tracking, and memory management. |
| `emr.py` | Event-memory aggregation and refinement implementations. |
| `groundingdino_api.py` | Adapter for a separately supplied crop-producing GroundingDINO script. |
| `qwen_api.py` | Visual question answering and Yes/No probability helpers. |
| `utils.py`, `logger.py` | Evaluation, file operations, and logging helpers. |
| `main.py`, `selfcheck700.py`, `huisu.py` | Earlier experimental entry points and helper implementations. |
| `Ped2_vidlist.npy`, `shanghaitech_vidlist.npy` | Video lists included with this snapshot. |

## Environment and required assets

Install a Python environment with a PyTorch build appropriate for your CUDA setup, then install the direct dependencies:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` inventories imports used by the source; it is **not a lockfile from the original experiments**. Exact tested versions, CUDA details, and environment validation remain to be published. The `clip` import refers to [OpenAI CLIP](https://github.com/openai/CLIP), installed from its official repository.

Before inference, supply:

- Extracted dataset frames and corresponding frame-level ground truth.
- Baseline anomaly predictions and frame captions with the expected CSV columns.
- Qwen2-VL-7B and YOLO checkpoints matching the experiment configuration.
- GroundingDINO, its weights, and the modified crop-producing adapter expected by this code. The caller uses a custom `-n` option and crop-file naming convention absent from the [upstream demo](https://github.com/IDEA-Research/GroundingDINO/blob/main/demo/inference_on_a_image.py).
- Optical-flow/speed priors and per-video evaluation CSVs. Their complete preparation scripts and files are not included.

## Configure local paths

Personal workstation paths have been replaced with shared configuration. Set the variables before starting Python; model input defaults intentionally use `/path/to/your/...` examples.

```bash
export PEER_VAD_DATA_ROOT="/path/to/your/datasets"
export PEER_VAD_WORK_ROOT="/path/to/your/peer_vad_workspace"
export PEER_VAD_MODEL_ROOT="/path/to/your/models"
export PEER_VAD_BASELINE_ROOT="/path/to/your/baseline_predictions"
export PEER_VAD_DINO_ROOT="/path/to/your/GroundingDINO"
export PEER_VAD_DINO_PYTHON="/path/to/your/groundingdino_env/bin/python"
```

Additional checkpoint overrides are `PEER_VAD_QWEN_MODEL`, `PEER_VAD_YOLO_WEIGHTS`, and `PEER_VAD_YOLO_V8_WEIGHTS`; see [.env.example](.env.example). Without `PEER_VAD_DINO_PYTHON`, the adapter uses the current interpreter. Workspace files default to `./outputs`; some existing intermediate/evaluation directories remain relative to the configured dataset root.

Dataset names are case-sensitive: included lists are `Ped2_vidlist.npy` and `shanghaitech_vidlist.npy`.

```text
/path/to/your/datasets/
  Ped2/testing/frames/<video_id>/*.jpg
  shanghaitech/testing/frames/<video_id>/*.jpg
/path/to/your/baseline_predictions/
  <dataset>/<dataset>_merged_sota.csv
  <dataset>/<dataset>_caption.csv
```

The baseline CSV needs `frame`, `label`, and a model-score column matching `--model`. The caption CSV needs `frame`, `answer`, and `pred`. Additional speed-prior and evaluation inputs are described in the reproducibility checklist.

## Entry points

These are configuration examples, **not verified reproductions of the published tables**. Required assets and the remaining code issues must be resolved first.

```bash
python generate_ar_based_mem.py --model AR --mem_version 1 --dataset Ped2 --ratio 0.1
python run.py --benchmark AR --version v2 --clean_mode emr_new_2 --mem_version 1 --dataset Ped2
```

After configuration, the combined launcher is:

```bash
bash run.sh
```

The launcher resolves its own directory and accepts `MODEL`, `MEM_VERSION`, `MODEL_VERSION`, `RATIO`, `DATASET`, and `PYTHON_BIN` overrides. `run.py` now reads actual command-line arguments instead of a development argument object. `python run.py --help` works before importing model dependencies.

## Release checklist

- [x] Public paper link, verified publication metadata, and complete BibTeX.
- [x] English source text and configurable local resource paths.
- [x] Direct dependency inventory and configuration examples.
- [ ] Exact experiment environment and checkpoint identifiers.
- [ ] GroundingDINO crop adapter and motion-prior preparation.
- [ ] Complete dataset, ground-truth, caption, and baseline preparation.
- [ ] Resolve deterministic runtime and evaluation issues in the code review.
- [ ] Per-benchmark configurations, all published ablations, and result artifacts.
- [ ] Clean-environment reproduction with paper-matching metrics.

## Optional notifications

Email helpers require `PEER_VAD_SMTP_USERNAME` and `PEER_VAD_SMTP_PASSWORD`. Optional recipient/host/port variables appear in `.env.example`. No real credentials are included. The documented commands do not invoke notification helpers. Keep local `.env` files out of version control.

## Citation

```bibtex
@inproceedings{yang2026peervad,
  author    = {Yang, Haocheng and Sun, Mingjie and Wu, Yupei and Lim, Eng Gee},
  title     = {{PEER-VAD}: Prior-enhanced Event Refinement for Video Anomaly Detection},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  series    = {MM '26},
  year      = {2026},
  month     = nov,
  pages     = {13107--13116},
  publisher = {ACM},
  address   = {New York, NY, USA},
  isbn      = {9798400722134},
  doi       = {10.1145/3767308.3835130},
  url       = {https://doi.org/10.1145/3767308.3835130}
}
```

For paper or code questions, please open an issue in this repository.
