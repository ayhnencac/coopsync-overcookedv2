# Selector training submission

Job **40800** (`iai-selector-train`) was verified in Slurm as **PENDING (Priority)**.
Submitted at 2026-12-03 12:13:29 cluster time. Scheduler estimated 12:43:07; this is
not a guaranteed start time. No training result is claimed and no wait for job
completion was performed, as requested.

- 1 H100, 4 CPUs, 32 GiB RAM; 45-minute wall ceiling.
- 865-parameter MLP, supervised marginal support prediction, 3 seeds × 20 epochs.
- Data: 2,000 train / 200 validation / 200 test scenes; 6 separate calibration scenes.
- Five limited-budget policies plus full/no-message references; frozen receiver
  evaluation runs only after the explicit calibration gate passes.
- 15 local tests passed. Remote CPU smoke completed in 25.67 seconds, including
  actual gradient updates, checkpoint reload and structural evaluation.
- Source hashes match the submitted release. Existing account jobs were untouched.

Remote release: `/home/hjh/interactive-ai-comm/releases/selector-20261203-115615`

Log: `/home/hjh/interactive-ai-comm/logs/selector-40800.log`

Outputs: `/home/hjh/interactive-ai-comm/outputs/selector-40800`

```sh
ssh llm-head 'squeue -j 40800'
ssh llm-head 'sacct -j 40800 --format=JobID,State,Elapsed,ExitCode'
ssh llm-head 'tail -50 /home/hjh/interactive-ai-comm/logs/selector-40800.log'
```

The request-conditioned selector imitates an analytic coverage teacher. This is a
trainable baseline, not evidence of novel communication learning or improvement
over the strong rule. Oracle supervision and symbolic answerability are clearly
separated from end-to-end VLM accuracy. If receiver calibration fails, the job
retains training results and records `receiver_gate_failed` instead of running an
uninterpretable comparison. See `selector/README.md` for full protocol and limits.
