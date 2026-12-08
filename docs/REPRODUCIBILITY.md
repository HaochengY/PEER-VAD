# Reproducibility review

## Material Passport

- Review date: 2026-12-08.
- Scope: public source inspection, English/path cleanup, entry-point checks, and comparison with an author-provided local manuscript carrying the published title, authors, and DOI.
- Verification status: **ANALYZED**. No full dataset inference or published-metric reproduction was run.
- Metadata: verified against [Crossref](https://api.crossref.org/works/10.1145/3767308.3835130).
- Version boundary: equivalence between the local manuscript and the ACM version of record has not been established. ACM full text could not be retrieved in this environment. Method/parameter observations below are manuscript comparisons, not a claim of reproducing the published implementation.

## Included in this cleanup

English comments, docstrings, prompts and messages; environment-based paths; publication/citation metadata; a direct dependency inventory; removal of embedded notification credentials; a portable launcher; and restoration of the modular runner's CLI. Numeric research thresholds and algorithm branches have not been retuned.

An existing mailbox authorization credential was present in public source. It is removed from current files and replaced with environment variables. Removal from current files does not revoke it or erase earlier Git history; the mailbox owner must revoke the old credential.

## Highest-priority missing materials

| Area | Missing or incomplete material | Why it matters |
| --- | --- | --- |
| Environment | Exact Python/PyTorch/Transformers/CLIP/Ultralytics/CUDA versions, device, and precision settings | The dependency inventory is not an experiment lockfile. |
| Models | Exact checkpoint revisions, hashes, and preparation instructions | Placeholder paths do not identify experiment artifacts. |
| Grounding/crops | Modified GroundingDINO script supporting `-n` and the expected crop names | The unmodified upstream demo does not implement this adapter contract. |
| Motion | Speed/optical-flow prior generation and referenced JSON schemas/files | Motion decisions cannot be reproduced from this source alone. |
| Baselines/captions | Predictions, caption generation, frame IDs, score directions, and ranges | Refinement assumes these inputs already exist. |
| Evaluation | Per-video CSVs, ground truth, and explicit frame correspondence | AUC depends on matching each score to the correct frame. |
| Datasets | Lists/adapters/configurations for Avenue, UBNormal, and UCF-Crime | Only Ped2 and ShanghaiTech video lists are included. |
| Experiments | Module/prompt/expert/cue ablations, parameter sweeps, fragmentation metrics, and clip-level throughput scripts | Current scripts do not establish coverage of every paper experiment. |
| Release artifacts | Expected result files, run metadata, data/checkpoint provenance, and an explicit code license | Traceable artifacts and defined reuse terms are still needed. |

## Deterministic code issues still to resolve

These issues are separate from language/path cleanup. Fix and test them before claiming an end-to-end reproducible release.

0. **Import-time private asset requirement:** `checker.py` unconditionally reads `WORK_ROOT/test_speed_error.json` at import. That file is not supplied, and the runner's `--speed_dict` option does not override this separate legacy global. Lazy, explicit resource initialization is needed.
1. **Unbound exception names:** handlers in `model/logic_flow.py::eval_frame_for_action` use bare `except:` then interpolate `e`, which is not bound there. Error handling can fail again.
2. **Uninitialized score field:** `model/logic_flow.py` reads `scores.real_vqa_conf`; `ExpertScores` does not initialize it, and VQA assigns it only after a successful inference path.
3. **Crop-frame parsing:** `model/logic_flow.py::get_last_evidence` uses the last numeric crop-name component. `339_2_dino_people.jpg` becomes frame 2, while tracking uses the first component, 339.
4. **Ignored threshold:** active `EMR` accepts `threshold` but passes fixed `0.85` into aggregation. Confirm the original experiment setting rather than silently retuning it.
5. **Import-time model loading:** `emr.py` calls `clip.load` during import; this can initialize or download weights. Make initialization explicit for clean-environment testing.
6. **Legacy interface mismatches:** `main.py` calls `EMR` without required `result_root`; `selfcheck700.py` calls `usr` with two arguments although its active definition accepts one. Legacy logger calls also require review against the current four-argument interface.
7. **Evaluation alignment:** `utils.py::evaluate_vad_results` pads/truncates arrays to reference lengths. Explicit frame-ID joins and a shared prediction schema are needed to establish correspondence.
8. **Custom grounding dependency:** a crop-producing adapter is still required. This cleanup switches grounding calls to checked argument lists, preserving paths containing spaces/braces and preventing command failures from being cached as genuine empty detections.
9. **Legacy inputs:** older scripts reference `file_list.npy` and development memory/speed files not included in the repository. They are not interchangeable with the released video lists without an explicit adapter.

## Paper-to-code questions

The local manuscript describes a training-free PBPM/EBAM pipeline; source uses MMG/EMR development names. Publish a mapping to active implementations, module switches, equations, and run configurations.

- Clarify the candidate-score rule: the manuscript combines `[0,1]` scores, `abs(score - 0.5) < epsilon`, and `epsilon = 0.65`, which includes every valid score. Check the final paper and original setting before changing a threshold.
- Confirm the actual checkpoint: the local body names Qwen2-VL-7B, but the associated citation is a Qwen2.5-VL report.
- Specify prior thresholds, propagation window, semantic/physical fusion, participant consistency, stop rules, normalization, score updates, and overlap handling.
- Specify EBAM segment selection, feature aggregation, Gaussian penalty, threshold, and parameter/frame/time units.
- Publish frame-level Micro-AUC and fragmentation-count code, fusion/smoothing settings, ablation configurations, and timing boundaries for clip-level results.

These are questions about reproducibility evidence and version correspondence; they do not establish that published results are incorrect.

## Validation boundary

Checks cover Python/shell syntax, English/private-path scans, isolated path/CLI behavior, and mocked notifications. They do not load checkpoints, contact SMTP, or reproduce benchmark metrics. Full validation requires the missing resources and a documented experiment environment.
