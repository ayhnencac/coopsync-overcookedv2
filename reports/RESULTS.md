# Feasibility review — 2026-12-03

## Recommendation

**Adjust and continue conditionally.** Frame this as a resource-bounded study of
representation-sensitive information transfer under imperfect visual extraction.
Do not claim a new graph benchmark, universal superiority of visual messages, or
that multiple agents outperform one agent. GITA and Talk like a Graph cover much
of the original representation question; the sender-error controls give this
course project a clearer, limited purpose. See `research/SURVEY.md` for eight
paper-specific method/evaluation reviews.

The six-scene Qwen2.5-VL-3B pilot now ran on one authorized H100. **Do not expand
this configuration to 24 scenes:** direct-image accuracy is only 52.8%, and five
of six structured extractions violate the schema. The initial gate therefore
fails. These results do not establish a modality advantage. Oracle/question-only controls also expose weak decoding. A final bounded prompt
calibration diagnostic is recorded below; no larger evaluation is warranted yet.

## Completed local experiments and checks

| Check | Observed result | Interpretation |
|---|---|---|
| Scene generation, seed 20261203, schema v2 | 24 scenes; 4/8/12 nodes; 288 queries | A small reproducible task set exists. |
| Truth-label control | Always-true answers score exactly 50% | Majority-label baseline is explicit; does not rule out query-pattern priors. |
| JSON/template round trip | Exact for all 24 graphs | Deterministic text encoders preserve graph data. |
| One-edge deletion per scene | Changes 13 of 288 queried answers | Sparse query accuracy can mask structural damage. This is NOT a VLM result. |
| Unit/integration checks | 9 tests pass | Observation isolation, invalid data, matched serialization, budget cap and loopback transport checked. |
| Simulated pipeline | 42 fixture calls for six scenes | Harness wiring works with deterministic responses; no model ability is evaluated. |
| Real inference | 6 scenes, 27 actual calls, job 40640 completed | Real frozen Qwen2.5-VL-3B inference; detailed results below. |

The edge-deletion experiment removes the first stored edge, so it is a deterministic
sensitivity example, not an estimate under random perceptual noise. It changes
13/96 direct-connectivity questions and none of the 192 positional questions.
This motivated edge precision/recall/F1 alongside aggregate accuracy. Exact values
are in `cpu_diagnostics.json`; reproduce with `diagnostics.py`.

## Pilot audit and changes

1. **Repeated connectivity questions:** the old generator could include both A--B
   and B--A as separate questions. Schema v2 samples unordered pairs for this
   relation. Positional questions remain directed.
2. **Rendering ambiguity:** restrict true and validated predicted edges to adjacent
   grid cells, avoid crossings/edges hidden behind unrelated nodes, and include
   shared coordinate axes. Rendered six-scene contact sheet inspected visually.
3. **Content confound:** natural-language generation can omit different facts from
   JSON extraction. Added deterministic prose from the same extracted graph used
   by JSON and diagrams. Free prose remains a separate end-to-end condition.
4. **Ground-truth leakage:** inference packet builders never load `private.json`.
   A sees no receiver questions; B sees only its questions plus the selected
   message/image. Tests mutate the private file and verify packets are unchanged.
5. **Oracle repair:** invalid graphs are rejected and failed matched conditions
   count as operational failures. No replacement with evaluator answers.
6. **Cost fairness:** log actual endpoint usage and latency when available. Images
   and text are not declared equal-cost. Cached sender extraction saves research
   calls but must still be charged to each deployment channel.
7. **Statistical unit:** paired scene bootstrap, with small-sample warning. No
   significance claim based on 288 correlated questions.
8. **Resources:** loopback-only, proxy/redirect-disabled client; explicit execution
   flag, persistent attempt ledger, no automatic retries in the HTTP runner. Separately authorized Slurm scripts
   perform persistent preparation and explicitly bounded inference.

## Protocol and run plan

Five receiver conditions: free prose, JSON, matched prose, diagram and original
image. Two sender calls per scene; one structured extraction is reused in three
channels. Maximum seven model calls per scene, 42 for six scenes and 168 for 24.
Schema failure can reduce actual calls and must remain visible in the report.

The pilot uses frozen Qwen2.5-VL-3B-Instruct, separate contexts, greedy generation,
640x640 PNG inputs and a 1,024-token completion ceiling. The current output cap is a
generous completion ceiling, not a calibrated cross-modal bandwidth constraint.
Reasoning-token behavior and image-token accounting must be verified for the chosen
endpoint before comparison. No model was selected merely to produce a favorable result.

Inspect the first six scenes manually. Operational pilot gates (heuristics, not
statistical tests): direct-image accuracy under 75% suggests a perception/readability
issue; all tested channels above 95% suggests saturation; inspect schema failures
before any performance attribution. These gates should be frozen before real runs.
If the task is useful and the measured budget permits, expand to 24 and then use
a fresh seed for held-out confirmation. Do not generalize from one model.

Oracle-graph and no-message controls are separate from the 42-call core run.
They were implemented and run after the pilot as an explicitly recorded protocol
revision within the remaining resource budget. Model selection, robustness across models,
and interactive feedback are subsequent steps, not completed results.

## Artifacts

- `proposal/proposal.tex` and `proposal/proposal.pdf`: editable source and two-page draft.
- `research/SURVEY.md`: literature evidence and positioning.
- `pilot.py`, `channels.py`, `harness.py`, `analyze.py`: task, channel, inference and evaluation code.
- `diagnostics.py`, `tests/test_harness.py`: reproducible diagnostics and verification.
- `reports/test_results.txt`, `cpu_diagnostics.json`, `pilot_contact_sheet.png`: local evidence.
- `outputs/packets_v2/analysis.json`: explicitly records `not_run`, not fake model scores.

## Outstanding prerequisites

The initially unavailable allocation was resolved after explicit user authorization
to submit a one-GPU Slurm job. Team names/emails remain blank by request; the final-course deadline and
the instructor's interpretation of pretrained-model-only ML components remain
unconfirmed. These do not prevent delivery of the requested proposal draft.

## Real six-scene model pilot

Remote run: `/home/hjh/interactive-ai-comm/outputs/smoke-40640`. Slurm reports
COMPLETED, exit 0, 110 seconds allocated on one H100 (including setup/loading).
Source, model SHA-256 manifest and dependency freeze remain on verified Ceph.
Aggregate-only export: `model_smoke_summary.json`. No training, paid API, or raw
model-output/dataset download was performed.

| Condition | Correct / 72 | Operational accuracy | Valid receiver runs |
|---|---:|---:|---:|
| Free sender prose | 41 | 56.9% | 6/6 |
| JSON from extracted structure | 7 | 9.7% | 1/6 |
| Matched prose from extracted structure | 6 | 8.3% | 1/6 |
| Diagram from extracted structure | 5 | 6.9% | 1/6 |
| Direct original image | 38 | 52.8% | 6/6 |

**Interpretation:** the three very low matched-channel rates include five
sender-schema failures scored as zero. They are operational pipeline rates,
NOT a clean modality comparison. Only one matched scene is usable, with JSON
7/12, prose 6/12 and diagram 5/12. Its sender coordinates and edges are correct.
The nominal paired interval in the machine summary is dominated by shared zero
failures and must not be used as evidence of representation superiority.

Failure reasons: non-adjacent reported edges in three scenes, out-of-range/invalid
coordinates in one, overlapping nodes in one. These are semantic/schema failures,
not necessarily JSON syntax errors. The strict validator may discard partially
useful messages; revising that policy would change the protocol and must be
reported separately. No oracle repair was applied. None of the 27 calls hit the
output-token ceiling; all receiver outputs parsed as JSON with Boolean answers.

Direct-image accuracy by relation: above 45.8%, left-of 58.3%, connectivity 54.2%.
Free-prose accuracy: above 45.8%, left-of 58.3%, connectivity 66.7%. With only six
scenes these are diagnostic observations, not reliable rank estimates.

The fast Transformers image processor was selected by the pinned 4.57.1 default;
input images contribute 529 image tokens per image. Greedy generation uses
`do_sample=False`; the model's unused temperature-generation warning does not
indicate stochastic sampling. Remote raw requests and responses are retained for
reanalysis. The primary low-performance gate was defined before this run.

## Post-pilot oracle and question-only model controls

Job 40645 completed 18 additional model calls on the same six development scenes,
using unchanged receiver instructions and the same model. Correct information is
intentionally supplied only in the two explicitly named oracle conditions.

| Diagnostic | Correct / 72 | Accuracy |
|---|---:|---:|
| Oracle JSON | 44 | 61.1% |
| Oracle deterministic prose | 38 | 52.8% |
| No message / questions only | 38 | 52.8% |

All answers parsed and none were missing. Oracle text does not solve the receiver
problem in this prompt configuration. This rules out treating visual extraction
as the only bottleneck; it does not identify whether instruction format, model
capacity or other factors cause the weakness. Job accounting reports 59 seconds;
cumulative allocation after the first two jobs is 169 seconds (2 min 49 sec).
`model_controls_summary.json` contains derived per-scene scores. These controls
were added after viewing the pilot and are exploratory, not preregistered tests.

## Final prompt-calibration diagnostic and decision

Job 40649 ran 12 further real calls on the same six development scenes. It requested
rationale-first JSON, explicitly stated argument order, and increased the output
ceiling to 2,048 tokens. This is a **bundled prompt intervention**, not a clean
single-factor chain-of-thought ablation. It does not alter the original pilot.

- Oracle JSON: 31/72 = 43.1% operational accuracy, including one missing/invalid
  answer object (12 answers scored wrong). Among the five parsed scenes: 31/60 = 51.7%.
- Direct original image: 40/72 = 55.6%, six parsed scenes.
- No output hit the token ceiling. This check does not demonstrate improvement.
- Job runtime: 106 seconds. All three jobs COMPLETED with exit 0.
- Final total: **57 real model calls, 275 GPU-seconds = 4 min 35 sec = 0.0764 GPU-hours**.
  At most one GPU was active at any time. Do not add `.batch` or `.extern` rows again.

**Decision: adjust and continue the topic, but stop scaling this configuration.**
A larger sample of these failures would not isolate representation effects. The
next development gate is reliable oracle-text decoding and direct-image competence,
followed by high enough extraction validity to support a paired comparison. Test
one modestly stronger VLM or a simpler task/prompt on a small calibration set;
freeze the resulting protocol before fresh-seed evaluation. Do not assume the
reasoning prompt helps, or use the pilot to select a favorable modality.

The model/scene setting is deliberately narrow. These results do not establish
that communication is unnecessary, images are worse, or contemporary frontier
models cannot solve the task. If calibration cannot meet useful competence and
validity gates within course resources, switch to a controlled text/graph error
robustness study rather than presenting failed comparisons as a positive finding.

Completed controls are in `controls.py` and `reasoning_diagnostic.py`; the main
harness remains unchanged. Raw remote payloads are retained at the three named
run paths; local JSON reports contain derived scores only.
