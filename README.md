# Spatial information transfer between multimodal agents

## Current project direction (2026-12-04)

The active course-project study is the [RGB communication benchmark](partner_loop/BENCHMARK.md), its [payload-essential RGB scene demo](partner_loop/payload_demo.html), [corrected results](reports/PARTNER_LOOP_RESULTS.md), [course report](reports/COURSE_PROJECT_REPORT_DRAFT.md), [focused related work](research/PARTNER_LOOP_RELATED_WORK.md), and [updated proposal](output/pdf/partner_loop_proposal.pdf) ([editable draft](proposal/partner_loop_draft.md)). A trained sender receives a partner's request, selects one RGB tile to transmit, and the receiver chooses its next request from the reply. All current primary generators build target-independent candidate sets. The main task uses a coordinate-free RGB glyph request and an RGB reply whose pixels are necessary for the joint decision; an eight-candidate version extends it to three turns. A corrected text-plus-RGB variant additionally asks the sender to follow a LEFT/RIGHT visual pointer, with valid pointers on both sides. The hardest task uses a one/two-hop visual pointer chain. Experiments compare spatial retention, adaptive interaction, intermediate visual supervision, and weight-tied recurrence.

## Earlier spatial-graph feasibility archive

The material below predates the RGB communication study. Its proposal and six-scene VLM pilot do not describe the current project or its main evidence.

A new request-conditioned selector training implementation is in [selector/README.md](selector/README.md). It trains a small MLP with supervised fact-coverage labels, retains frozen VLMs, and includes calibration gates. The results below are the earlier inference-only pilot, not selector-training results.

Course-project feasibility package, 2026-12-03. **The real six-scene Qwen2.5-VL-3B
pilot completed.** Direct-image accuracy was 52.8%, free prose 56.9%, and five of
six structured extractions failed validation. Recommendation: adjust the task/model
calibration before scaling; these results do not identify a better modality.
CPU diagnostics, transport fixtures and real model results are reported separately.
Including two post-pilot diagnostic runs, 57 genuine model calls used 275 GPU-seconds
(4 min 35 sec). No training or paid API was used.

## Read first

- [Two-page proposal](proposal/proposal.pdf) and [editable LaTeX](proposal/proposal.tex).
- [Eight-paper focused review](research/SURVEY.md): methods, evaluations and overlap.
- [Feasibility findings](reports/RESULTS.md): recommendation, evidence and limitations.
- [Remote resource check](reports/RESOURCE_CHECK.md) and [execution record](reports/EXECUTION_STATUS.md): storage checks, authorization and job accounting.
- [Six-scene preview](reports/pilot_contact_sheet.png).

The revised scope is **representation-sensitive error propagation after an
imperfect visual sender**, not simply a new text-versus-image benchmark. GITA and
Talk like a Graph already cover important representation comparisons. Read the
review before using novelty language.

## Experiment

Sender A sees a spatial graph image but not B's questions. Receiver B sees private
questions but not the source image. A's extracted structure is reused as canonical
JSON, deterministic prose and a diagram; these preserve the same facts. Free-form
sender prose is a separate end-to-end baseline. Direct-image access by B is a
diagnostic reference, not a guaranteed upper bound.

Scenes have 4/8/12 nodes on a 4x4 grid and adjacent-cell edges. Twelve questions
per scene test left-of, above and direct connectivity. Truth values are balanced
within each relation. The diagram axes and JSON coordinates share one convention.
This deliberately narrow single-message task does not establish long-horizon or
human collaboration performance.

## Reproduce local checks (no GPU, model download or API)

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python pilot.py generate
.venv/bin/python pilot.py selfcheck
.venv/bin/python diagnostics.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python harness.py --output outputs/packets_new
.venv/bin/python analyze.py --run outputs/packets_new
```

The packet-only analysis must report `not_run`, never model scores. Use a fresh
output directory; the runner refuses to overwrite an existing run. Generated
data are schema v2, seed 20261203. Regenerating this directory replaces its tasks;
use `--root outputs/heldout --seed 20261204` for a separate future dataset.

Files per task:

- `sender.png`: A's sole scene observation.
- `receiver.json`: B's query set.
- `private.json`: evaluator truth, never passed to inference packet builders.

`pilot.py score --task n04_00 --prediction answers.json` scores a manual prediction
object mapping `q00` etc. to JSON booleans. Missing or non-Boolean answers are wrong.

## Model execution

The completed core run is `/home/hjh/interactive-ai-comm/outputs/smoke-40640` on
`llm-head` storage. Raw requests/responses and weights remain remote; only derived
metrics are saved locally in `reports/model_smoke_summary.json`. The source and
model manifests and environment freeze are retained on Ceph. This run used a
local Transformers adapter, not the alternative HTTP transport below.

```sh
python local_inference.py --model-path /verified/persistent/model \
  --root /verified/persistent/pilot --output /verified/persistent/new-run
python analyze.py --root /verified/persistent/pilot --run /verified/persistent/new-run
python summarize_run.py --run /verified/persistent/new-run
```

`remote/smoke.sbatch` records the one-H100 preflight and wall limit. Its paths are
specific to the verified Slurm environment; inspect/adapt them before reuse.
`remote/bootstrap.sh` records CPU-only preparation using Transformers 4.57.1,
Torch 2.8.0+cu128 reused from an existing environment, and official ModelScope
weights with SHA-256 checks. It creates an isolated dependency overlay; no existing
packages are upgraded. The Hugging Face network was unavailable in this session.


Only after an existing permitted idle allocation/service and its actual storage
and cache paths pass the resource checks, expose its already-running VLM endpoint
through a local loopback connection. The optional scripts in `remote/` document the separately authorized Slurm workflow.
The endpoint must support OpenAI-compatible `/v1/chat/completions` with PNG image
data URLs. Supply the actual served model identifier. No API keys are needed or
read by this loopback-only client.

```sh
.venv/bin/python harness.py --execute \
  --endpoint http://127.0.0.1:8000/v1 --model ACTUAL_SERVED_MODEL \
  --scenes 6 --max-calls 42 --max-seconds 1800 \
  --output outputs/model_smoke
.venv/bin/python analyze.py --run outputs/model_smoke
```

This command is documentation, **not evidence of a completed run**. The client
disables proxies and redirects, makes no paid requests and has no automatic retries.
Every attempted call consumes the persistent call budget; failures stop the run.
Raw requests, responses, usage, latency, extraction failures and a run manifest are
saved. After a schema-invalid sender extraction, the three matched conditions fail
together; ground truth is never substituted.

There are two sender calls and five receiver calls per scene: up to **42** calls
for six scenes, **168** for 24. The template-prose control adds one receiver call
per scene compared with the earliest 36/144-call plan. Check endpoint compatibility,
reasoning-token handling and measured latency before increasing scale.

The client time limit does **not** bound the server's allocation lifetime or cancel
server-side work after HTTP timeout. Enforce an external watchdog and cumulative
one-GPU-hour accounting, including startup and model loading. Preserve all unrelated
jobs, Pods and allocations. The user separately authorized one new Slurm GPU request and persistent model preparation for this pilot. Reusing these commands still requires resource and storage checks.

## Analysis and interpretation

`analyze.py` reports scene/relation accuracy, missing/invalid answers, coordinate
recall, edge precision/recall/F1 and conditional agreement with extracted content.
It distinguishes missing runs from failed outputs. Paired scene bootstrap intervals
are exploratory with six scenes. Endpoint token details may be unavailable; absent
usage is unknown, not zero. Count sender cost in every deployment comparison even
though extraction is cached between experimental encodings. PNG bytes are not
model image tokens, and max-output-token limits are not equal-cost channel budgets.

`controls.py` is a separate post-pilot model diagnostic with explicit oracle JSON,
oracle prose and question-only access. Oracle data are intentionally read only in
this named diagnostic; the main sender/receiver harness remains blind. Constant-label
and fixture baselines are software checks, not substitutes for model controls.

## Build proposal

```sh
tectonic --outdir proposal proposal/proposal.tex
pdfinfo proposal/proposal.pdf
mkdir -p tmp/pdfs
pdftoppm -scale-to 1600 -png proposal/proposal.pdf tmp/pdfs/proposal
```

Tectonic may retrieve public TeX dependencies on its first run. The delivered PDF
has two A4 pages; both were rendered and visually inspected. Team information is
blank by request. Final project deadline and course grading interpretation remain
unconfirmed; proposal deadline in the supplied requirements is Dec 13, 23:59.

## Files

`pilot.py` generates/scores tasks; `channels.py` validates and encodes messages;
`harness.py` handles observation boundaries and inference; `analyze.py` scores saved
outputs; `diagnostics.py` reproduces CPU sensitivity checks; `tests/` checks the
pipeline using fixtures. `research/papers/sources.json` records primary-paper URLs.
