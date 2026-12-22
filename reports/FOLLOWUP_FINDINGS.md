# Follow-up: stronger baselines and receiver calibration

## What is now supported

CPU audit job 41108 completed on the original 200 test scenes and 200 new scenes.
With four facts, averaged across three trained seeds:

| Split | Learned | Original greedy | Random-tie greedy | Completion-aware ties | Exact reference |
|---|---:|---:|---:|---:|---:|
| Original | 80.13% | 76.13% | 76.15% | 81.38% | 81.38% |
| Fresh | 77.00% | 71.75% | 71.98% | 78.38% | 78.38% |

These are symbolic answerability rates, not VLM answer accuracy. The apparent
advantage over the original rule survives random tie breaking, but disappears
against a better deterministic tie-break rule that favors completing questions.
On fresh scenes the learned-minus-strong-rule difference is -1.375 percentage
points; scene-bootstrap 95% interval is approximately [-2.083, -0.792] points.
Thus this is not evidence that learning is better than a strong analytic baseline.
At budget eight all non-random query-aware policies saturate at 100%.

The exact support-set enumerator was verified against brute force in tests. It
uses task-support structure, not true/false answer values. Exact selection is a
diagnostic reference; ties and fact count are handled explicitly. The learned
policy remains the previously trained policy; this is not a retraining result.

## Leakage protection

Initial audit job 41103 failed because generated fresh data overlapped old scenes.
No leaked-split scores were accepted. The revised generator rejects old scene
hashes before evaluation, then verifies disjointness against all four old splits.
Job 41108 used that corrected split. The fixed generation seed is 20261220;
rejections depend on identity only, not outcome. Summary and rejection metadata
are in `selector_tie_audit_summary.json`.

## Receiver finding

Job 41104 completed 72 single-question calibration calls in 53 GPU-seconds.
Full information: 45.83%; no message: 54.17%; direct image: 41.67%.
The predeclared calibration gate failed, so the held-out comparison was skipped.
One-question delivery did not fix this 3B configuration. This does not establish
that stronger models fail, or that the selection method has no utility.

## Submitted next tasks

- 41115: CPU-only preparation of official Qwen2.5-VL-7B-Instruct weights on Ceph;
  verifies file sizes and SHA-256, 25-minute ceiling, no GPU during downloads.
- 41116: one-H100 receiver calibration and gated selector evaluation, 15-minute
  ceiling, depends on successful completion of 41115. Invalid dependency cancels
  the GPU job. Calibration is 72 calls; if passed, up to 336 additional calls test
  learned/random/original greedy/completion-aware greedy/exact/full/no-message
  conditions with JSON and prose on six test scenes, using oracle source facts.

Do not claim 7B results until that job runs. Sources, raw outputs, model weights
and checkpoints remain remote. No unrelated jobs or Pods were changed.
The CPU audit and 3B receiver diagnostic are terminal; the new 7B jobs are tracked
in `followup_submission.json`.

## Implication for the project

The current MLP is a useful learned baseline, not yet an improvement over strong
rules. Further training on the same analytic coverage target is unlikely to prove
that learning is necessary. First establish a competent receiver with the queued
7B experiment; only then consider learning against measured receiver utility or
uncertain/cost-sensitive facts. Retain the stronger rule in every future comparison.

### Submission recovery

Compute-node preparation 41115 failed with connection timeouts to ModelScope;
41116 was cancelled automatically by the failed dependency, consuming no GPU.
The same official repository GET succeeded on llm-head. Replacement GPU job
**41125** was submitted held, with a bounded CPU-only login-node downloader
(PID 2823716) writing exclusively to verified Ceph. The control script verifies
all file sizes/hashes before `scontrol release 41125`; if preparation fails it
cancels only this new job. It does not unhold any pre-existing user jobs.
The current receiver output/log paths end in `41125`, not `41116`.
No 7B performance result is claimed at this point.
