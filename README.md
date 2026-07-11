# PEER-VAD

> Official repository for **PEER-VAD**, accepted by **ACM Multimedia (ACM MM)**.

[![Paper](https://img.shields.io/badge/Paper-arXiv%20coming%20soon-b31b1b.svg)](#)
[![Code](https://img.shields.io/badge/Code-coming%20soon-lightgrey.svg)](#)
[![Conference](https://img.shields.io/badge/ACM%20MM-Accepted-blue.svg)](#)
[![Task](https://img.shields.io/badge/Task-Video%20Anomaly%20Detection-green.svg)](#)

PEER-VAD is a multimodal reasoning framework for video anomaly detection. The project explores how vision-language models, event-level memory, and evidence-guided reasoning can be used to identify abnormal events in surveillance videos.

The arXiv paper and cleaned code release are being prepared.

## News

- **2026.07**: PEER-VAD has been accepted by ACM Multimedia.
- **Coming soon**: arXiv preprint, cleaned code, checkpoints, and detailed running instructions.

## Overview

Video anomaly detection requires more than assigning frame-level anomaly scores. Many abnormal events are temporal, sparse, and context-dependent: a single frame may be ambiguous, while the surrounding event trajectory provides the key evidence.

PEER-VAD is designed around event-level reasoning. It builds and refines multimodal event memory from video evidence, then uses this memory to support more reliable anomaly localization and post-processing.

## Key Ideas

- **Multimodal event reasoning**: Uses visual evidence and language-level event descriptions to reason about abnormal behavior.
- **Event-level memory construction**: Aggregates frame evidence into event periods instead of treating every frame independently.
- **Evidence-guided verification**: Checks candidate abnormal events with localized visual evidence and expert-style verification rules.
- **Temporal refinement**: Refines noisy event predictions through memory cleaning and event-level post-processing.
- **Practical VAD setting**: Targets standard video anomaly detection benchmarks such as ShanghaiTech and UCSD Ped2.

## Repository Status

This repository is currently under preparation for public release.

| Item | Status |
| --- | --- |
| Paper | arXiv coming soon |
| Code | coming soon |
| Checkpoints | coming soon |
| Data preprocessing | coming soon |
| Evaluation scripts | coming soon |

## Method

The current implementation contains the core components used by PEER-VAD:

- `AnomalyDetector`: verifies candidate abnormal events with visual and multimodal evidence.
- `MemoryManager`: stores and updates event-level memory.
- `TrackState`: maintains temporal state for event tracking.
- `EMR`: performs event memory refinement and post-processing.
- `run.py`: provides the main experimental pipeline.

More stable APIs and reproducible scripts will be released after code cleanup.

## TODO

- [ ] Release arXiv link.
- [ ] Release cleaned inference code.
- [ ] Release environment setup instructions.
- [ ] Release dataset preparation scripts.
- [ ] Release benchmark evaluation commands.
- [ ] Release citation information.

## Citation

If you find this work useful, please consider citing our paper. The BibTeX entry will be updated after the arXiv/proceedings version is available.

```bibtex
@inproceedings{peer_vad,
  title     = {PEER-VAD},
  author    = {Coming soon},
  booktitle = {Proceedings of the ACM International Conference on Multimedia},
  year      = {2026}
}
```

## Contact

For questions about the paper or code release, please open an issue in this repository.
