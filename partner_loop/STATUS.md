# Partner loop experiment status

The first remote pilot, Slurm job 41544, completed in 13 seconds. The observed
accuracy for seed 11 was self 0.6641, feedback-to-head 1.0000, and feedback-to-loop
1.0000. Jobs 41545 and 41546 were submitted as dependent replications. At the last
check, 41545 was running on one H100 and 41546 was pending its dependency.

The pilot exposed an environment weakness. The receiver compares the selected RGB
patch directly against candidate pixels that were constructed from the same source
patch plus small Gaussian noise. This makes the correct tile almost perfectly
identifiable once either feedback-conditioned policy selects it. Those 100% scores
cannot distinguish representation updating from choosing a relevant crop. The
current jobs are retained as diagnostic replications; they are not a positive
AdaLoop-style result. Next work is a harder environment with independent
appearance variation, a non-ceiling receiver, and equalized conditioning capacity.
All remote outputs stay on the verified Ceph mount.

2026-12-04 follow-up. Job 41545 completed successfully with three seeds; both
feedback-to-head and feedback-to-loop retained 100% pilot accuracy. Job 41546
remains pending its configured BeginTime. The noise-adjusted job 41553 is pending
resources and has no outcome yet. This is a verified scheduler wait, not a claim
that the harder experiment has run.

2026-12-04 01:22 CST update. We retired the direct-copy RGB task as a diagnostic. The cross-view independent-rendering version (jobs 41568 failed due to a shape bug, then 41570 and corrected 41571 completed) still saturated because the color request located the target tile almost exactly. The attribute-query task now requires A to inspect one of sixteen spatial marks in each 8x8 RGB tile after receiving B's discrete request. The developmental job 41572 gave task accuracies self 0.693, head 0.789, loop 0.996 (one seed, 300 steps, 0.1 test noise). Three-seed 2,000-step replications 41573 and 41574 completed. A 2,000-step, three-seed two-turn exact-distribution run at width 8 (41579) completed; width 32 (41580) completed. At width 64 and 4,000 steps (41582), the head baseline largely catches up. Thus the effect is a constrained-capacity/training efficiency result, not a universal dominance claim. Control job 41584 (oracle/random/cue-swapped/noise stress) and adaptive second-query job 41594 are pending; inspect their logs and aggregate results before finalizing any claim. All jobs use one allocated GPU at a time, with Ceph and node disk checks; no remote model/data payload was copied locally.

2026-12-04 01:45 CST update. The stateful `env.py` protocol passed a seeded smoke check that its reply-only candidate scorer equals the earlier batch scorer. Exact-distribution adaptive 16-mark results over three training seeds: width 8 self 0.3757, head 0.7880, loop 0.9894; width 32 self 0.3766, head 0.9812, loop 0.9891. At width 64/4k, head and loop are both near 0.99. Adaptive second requests on the held-out control set scored 0.9873 for the width-8 loop; fixed/random requests about 0.74; first request shuffling 0.5923. Depth 1/2/3 weight-tied visual-body experiments on this easy version all reach about 0.989 for query-conditioned vision, so no recurrence-specific gain is established there.

The 64-mark 16x16 RGB version is harder. At 6k updates and width 16, three-seed mean task accuracy with the original whole-crop structural receiver is self 0.3511, head 0.5157, loop 0.8693; width 64 head 0.5238, loop 0.8692. The original receiver's oracle ceiling is only 0.8813 on one new seed. A query-focused receiver that compares the requested local mark raises the oracle to 1.000 at noise 0.1 and 0.9751 at noise 0.2; the same width-16 loop checkpoints reach 0.9868 and 0.9351 respectively on that new seed. However a stronger spatial-attention late baseline (job 41628, pending final aggregation at this writing) substantially narrows the early/late gap. The main claim must be capacity and information-preservation dependent; do not claim intrinsic AdaLoop superiority. Jobs 41636-41638 test depth and stronger controls; a one-seed longer-training run is scheduled for 04:00. Keep monitoring actual Ceph/node storage and cumulative GPU allocation.
