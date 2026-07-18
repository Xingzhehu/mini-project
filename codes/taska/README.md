# Qwen3 ALFWorld TCOD reproduction

Run the whole requested sequence with:

```bash
bash /data3/zlh/huchenhao/codes/taska/run_tcod_alfworld.sh
```

It uses the already present `Qwen3-4B-Instruct` as the student and downloads
the official `Qwen/Qwen3-30B-A3B-Instruct-2507` teacher only if it is absent. The
sequence is teacher (seen + unseen) evaluation, vanilla OPD, TCOD-B2F,
TCOD-F2B, then full seen + unseen evaluation of each student checkpoint.

The released TCOD training hyperparameters are retained (250 updates, batch
size 16, train batch size 64, LR 1e-6, KL coefficient 1, max 30 environment
steps and curriculum checkpoint schedules). The only changes are the resource
topology required by this server: its four idle GPUs (0–3) run one 4B rollout
engine, the 30B teacher with TP=2, and the one-GPU FSDP trainer. TensorBoard
is used so metrics remain local and do not require a W&B login.

Artifacts for each run are written to `outputs/runs/<run-id>/`. The final
`reports/metrics_report.md`, `reports/all_scalars.csv`, and
`reports/kl_divergence.png` contain success rate, KL curve, stability
(tail standard deviation and step-to-step change), and the automatic
stable-by convergence estimate.
