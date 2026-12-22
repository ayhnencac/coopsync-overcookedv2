# Execution completed — 2026-12-03

The user authorized new GPU allocation after the initial read-only resource review.
All work used one GPU at a time; no existing jobs, Pods or holders were altered.

| Job | Purpose | Node | Calls | Allocated seconds | State |
|---|---|---|---:|---:|---|
| 40640 | Six-scene main pilot | llm-node08 | 27 | 110 | COMPLETED |
| 40645 | Oracle JSON/prose and no-message controls | llm-node02 | 18 | 59 | COMPLETED |
| 40649 | Rationale-first prompt calibration | llm-node02 | 12 | 106 | COMPLETED |

Total: 57 genuine model calls, 275 GPU-seconds (4 min 35 sec; 0.0764 GPU-hours).
All parent jobs exited 0. `gpu_accounting.txt` contains scheduler evidence.
The first run can use fewer than its 42-call ceiling because invalid extraction
skips three receiver calls, while those channels count as operational failures.

Model: Qwen/Qwen2.5-VL-3B-Instruct, frozen BF16, Torch 2.8.0+cu128,
Transformers 4.57.1, fast image processor, greedy generation, one H100 80 GB.
All model files passed official ModelScope size/SHA-256 checks. Dependencies are
isolated from the reused Torch environment. Initial mirror failures were resolved
before any GPU allocation; the working dependency mirror was Aliyun.

Remote root: `/home/hjh/interactive-ai-comm`. Actual Ceph mounts, >20 GiB capacity,
write access and GPU idleness were checked on each compute node. About 60 TB Ceph
space was available. All large payloads and configured caches/temp paths use Ceph.
Node-root and Ceph capacity were monitored every 30 seconds. No Kubernetes workload
was launched; no TLS checks were bypassed. Raw data/weights/responses remain remote.

Runs: `outputs/smoke-40640`, `outputs/controls-40645`, `outputs/reasoning-40649`.
Source/model manifests and the environment freeze remain at the remote root.
Aggregate metrics are saved locally in `model_*_summary.json`.

Recommendation: adjust and continue; do not expand the current configuration to
24 scenes. See `RESULTS.md` for results, failure interpretation and next gates.
