# Request-conditioned fact selection: queued training implementation

This implements the revised two-turn protocol: the receiver sends its four-question
request; a small learned selector chooses facts to send under a fact-count budget.
The pretrained VLM remains frozen. The training target is analytic marginal
question-support coverage, **not measured language-model reward**. This first stage
is supervised imitation of a strong coverage rule; beating that rule is not assumed.

## Data and observations

Generate 2,000 training, 200 validation, 200 held-out test and six calibration scenes
at independent fixed seeds. Scene hashes are deduplicated across all splits. Scenes
contain 4, 8 or 12 nodes. Each request samples four questions from the original
balanced question bank; each four-question request is not necessarily balanced.

Candidate facts are (1) a node's position or (2) its **complete** neighbor list,
including explicit empty lists. Absence of a transmitted edge never means the edge
is absent. The selection policy sees fact kind/node, relation and request endpoint
matches, and which relevant facts have been sent. It sees no coordinates, neighbor
values, truth labels, arbitrary node-ID embeddings or invented confidence scores.
Its scores are summed across the requested questions. Transmitted facts are sorted
canonically so ranking order is not an additional covert channel.

Training uses oracle scene facts to separate selection learning from perception.
The gated VLM evaluation explicitly separates oracle facts from a visual sender's
extracted facts. Sender extraction uses the existing frozen VLM and strict schema;
invalid extraction is logged, never repaired with evaluator truth. This does not
train a visual extractor or prove robustness to perceptual errors.

## Training and controls

A shared 9-32-16-1 MLP predicts marginal support gained by adding a candidate fact.
There are three sampled selection states per training scene, including the empty
state. Position questions receive half support per endpoint; direct-edge questions
require the complete neighbor list of either endpoint. The loss is MSE, optimized
by AdamW for 20 epochs at three seeds (11, 22, 33). Best checkpoints are selected
only by validation MSE; test scores never select the checkpoint.

Structural tests compare learned selection, random (five repeats), fixed order,
request-frequency heuristic, and analytic greedy coverage at budgets 1/2/4/8.
Full-message and no-message references are also included; full-message is explicitly
outside the limited budget. Greedy coverage is the teacher, not a proven global
optimum. Report any tie or failure to improve honestly. Structural answerability
and partial support are diagnostics, not VLM accuracy.

## Frozen receiver evaluation

After training, calibrate the existing Qwen2.5-VL-3B-Instruct on six separate scenes.
Require full-information JSON accuracy >=80% and >=15 percentage points above the
question-only baseline. If this fails, save `receiver_gate_failed` and skip the
held-out VLM sweep; training and structural results are still retained. Require
direct-image accuracy >=75% before attempting the visual-sender branch.

If calibration passes, evaluate six held-out scenes with budgets 2/4, four policies
(learned/random/frequency/greedy), and three content-matched formats (JSON, prose,
known-position grid plus complete adjacency-list cards). Full/no-message/direct-image
references are included. At most 330 model calls are needed with both source branches;
a hard cap of 384 attempts and a 1,800-second inference budget apply. Raw calls,
usage, latency, parse failures and sender schema failures remain remote.

Budgets count facts, NOT tokens: neighbor-list lengths vary, and image tokens have
different costs. All formats reuse the same selected facts. Token/time costs are
logged; any deployment cost comparison must charge sender extraction separately.
The four-question request is a first-turn communication cost shared by policies.
The diagram is a grid plus adjacency cards, not a complete reconstructed graph.

## Run

From the project root, with the existing pinned inference environment:

```sh
python -m unittest discover -s tests -v
python -m selector.pipeline --smoke --device cpu \
  --model-path /verified/persistent/model --output /verified/persistent/unique-smoke
python -m selector.pipeline --device cuda \
  --model-path /verified/persistent/model --output /verified/persistent/unique-run
```

The smoke run trains one seed for two epochs on 8/4/4 scenes and does not load a VLM.
It checks tensor/loss/backpropagation, checkpoint reload, selection and evaluation.
It is not an experiment result. Output directories cannot be silently reused.

`remote/selector.sbatch` requests one H100, four CPUs, 32 GiB RAM and a 45-minute
wall limit. It verifies the actual Ceph mount, available capacity, write access,
GPU idleness and source hashes; all output/cache/temp paths point to Ceph. No model
download, external paid API, Pod replacement or unrelated job mutation occurs.

Output layout: `status.json`, `data/manifest.json`, `training/seed-*.pt`, training
curves, per-seed structural test results, and `receiver/` raw calls/calibration/
evaluation. Check Slurm exit state AND `status.json`; a submitted job is not a
successful training run. A failed receiver gate is an explicitly recorded result,
not evidence that the learned communication policy improves downstream accuracy.
