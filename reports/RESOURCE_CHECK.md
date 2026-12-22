# Read-only resource inspection — 2026-12-03

No remote inference, preprocessing, download, job submission, allocation release,
job unhold, cache mutation or file transfer was performed. Remote payloads remain
remote. Local paper downloads are public publications, not remote experiment data.

## Observations

- SSH entry: `llm-head`. Several connections timed out during banner exchange;
  later independent read-only commands succeeded.
- Login host: `llm-head`, account `hjh`.
- `squeue` is Slurm 25.11.8 (`/opt/slurm/25.11.8/bin/squeue`). `kubectl` and
  `nvidia-smi` were not found in the login shell PATH. This does not prove their
  absence from all environments or nodes.
- `squeue -u hjh` returned four PENDING jobs, all `JobHeldUser`, requesting
  respectively 8, 1, 8 and 1 GPUs. No RUNNING job appeared. These pending jobs are
  unrelated existing work and were left unchanged.
- `/home/hjh` resolves to a mounted Ceph filesystem. `df -h .` showed 112 T total,
  45 T used, 68 T available. This is filesystem-wide capacity, not verified user
  quota or compute-node availability.
- `/home/hjh/storage` points to `/mnt/oss/user/hjh`. The mount at `/mnt/oss` is
  `JuiceFS:llm-oss-zstd` (`fuse.juicefs`); `df` reported 1.0 T total / 1.0 T free.
  A FUSE/object-storage free-space report does not certify backend quota or local
  cache isolation. `/data/cache` and `/data/juicefs-cache` exist; their backing and
  usage were not verified.
- A bounded depth-3 directory search under the known assignment cache, default HF
  cache and user object-storage directory returned no Qwen/LLaVA/InternVL/hub
  directory matches. This is not an exhaustive model inventory.

## Decision

**Remote inference gate fails.** No existing running GPU allocation was verified.
No compute-node PVC/mount mapping, GPU idleness, cache isolation, node ephemeral
usage or model service has been established. Login-host Ceph is not a substitute
for those checks. The Slurm view also does not establish a Kubernetes PVC.

The user forbids new GPU requests for this goal. Therefore the 6-scene VLM pilot
was not launched. GPU hours used: **0**. Paid API calls: **0**. Real model calls: **0**.
Model-dependent feasibility remains an open question; all reported numeric local
diagnostics concern deterministic code only.

## What would unblock inference later

An already allocated, explicitly reusable idle GPU/job or an authorized existing
local inference service, plus the model identifier and storage/cache paths. Before
any compute: inspect the actual node mount and capacity, account quota, backing of
temporary/cache paths and ephemeral usage; resolve the PVC requirement for this
Slurm environment with the user if it cannot be verified. Do not release unrelated
allocations or unhold jobs to make one available.

The harness has request/time limits, but it does not control a server's lifetime
or GPU allocation. A timed-out HTTP request may continue server-side. Any future
run needs an external job/service watchdog and accounting for startup/model loading
within the one-GPU-hour cap. Do not treat the CLI timer alone as GPU accounting.

## Superseding execution record (after explicit authorization)

The user subsequently authorized a new GPU allocation if needed. The original
no-allocation findings above are historical, not the final execution status.
Kubernetes access to yw/sz remained unavailable (TLS trust / authentication / endpoint
errors); no certificate verification was bypassed and no Pod was changed.

The executed workflow uses Slurm hosts with the existing Ceph home mount, not a
container writable layer. Both compute-node preflights verified `/home/hjh` as
Ceph, wrote/deleted a tiny test file, required >20 GiB available, and found about
60 TB free. The login preparation required >30 GiB. Model shards (~7.5 GB),
dependencies, datasets, outputs and all configured inference caches/temp paths
reside in `/home/hjh/interactive-ai-comm`. Model weights came from Qwen's official
ModelScope repository; each file was checked against repository size and SHA-256.

- Job 40640: llm-node08, one H100 80 GB, 4 CPUs, 32 GiB RAM, COMPLETED, 110 s.
- Job 40645: llm-node02, same allocation size, COMPLETED, 59 s.
- Both start checks found ~84.5 GB CUDA free and no existing compute process on
  the assigned GPU. No existing trainer, holder, job or Pod was stopped or modified.
- Initial node-root free space: ~412 GiB (node08), ~338 GiB (node02). Bounded
  30-second disk monitors record both Ceph and node root/tmp usage under `logs/`.
- Original account jobs 33542, 32842, 32781 and 32762 were left held and untouched.
- Initial dependency source stalled and the Tsinghua mirror denied access; only
  this project's installer was stopped. Aliyun pip mirror succeeded. No GPU was
  allocated during downloads or environment preparation.
- Raw inference payloads, generated remote datasets and weights remain remote.
  Local reports contain derived metrics and accounting only.

The final accounting for all project jobs is in `gpu_accounting.txt`; count only
parent job rows, not `.batch`/`.extern` duplicates. Queue time is not GPU time.

- Final job 40649: llm-node02, one H100, COMPLETED, 106 s; the same storage and
  idle-GPU preflights passed. Final total is 275 GPU-seconds (0.0764 GPU-hours).
