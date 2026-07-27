# TCOD ALFWorld: Official Reproduction and AlphaApollo

This workspace contains two ALFWorld implementations of TCOD (Temporal
Curriculum for On-Policy Distillation):

- `TCOD/`: the official Trinity-RFT implementation.
- `AlphaApollo/`: a native AlphaApollo/verl implementation.

Model weights, ALFWorld data, checkpoints, and training outputs are kept out
of Git.

## Layout

```text
.
├── TCOD/                                  # Official TCOD / Trinity-RFT code
│   ├── TCOD_examples/alfworld/             # Official ALFWorld examples
│   └── trinity/common/workflows/envs/      # Official workflows
├── AlphaApollo/
│   ├── examples/configs/tcod_alfworld.yaml # Native 3-GPU configuration
│   ├── alphaapollo/workflows/tcod_alfworld.py
│   ├── alphaapollo/core/environments/alfworld_tcod/
│   └── alphaapollo/data_preprocess/prepare_alfworld_tcod_data.py
└── codes/taska/
    ├── run_tcod_alfworld.sh                # Official B2F/F2B launcher
    ├── run_student_eval_unseen.sh          # Official unseen evaluation
    ├── configs/                            # Local TCOD YAML files
    └── scripts/prepare_alfworld_data.py    # ALFWorld split preparation
```

## Prerequisites on this machine

```text
Conda environment: /data3/edagroup/tcod/env
Student model:     /data3/dlx/models/my_downloads/Qwen3-4B-Instruct
Teacher model:     /data3/zlh/huchenhao/models/Qwen3-30B-A3B-Instruct-2507
ALFWorld data:     codes/taska/data/alfworld/
ALFWorld games:    codes/taska/alfworld/
```

```bash
source /home/edagroup/miniconda3/etc/profile.d/conda.sh
conda activate /data3/edagroup/tcod/env
```

For another machine, update the model/data paths in the YAML files or provide
the corresponding script environment variables. Download game files with
`alfworld-download --data-dir <path>` and prepare local JSONL splits with
`codes/taska/scripts/prepare_alfworld_data.py`.

## Official TCOD reproduction

The local launcher validates models and data, starts Ray, then runs TCOD-B2F
and TCOD-F2B. It requires four idle GPUs: student training (1), teacher TP=2
(2), and student rollout (1).

```bash
cd /data3/zlh/huchenhao
CUDA_VISIBLE_DEVICES=0,1,2,3 bash codes/taska/run_tcod_alfworld.sh
```

Local configs are `codes/taska/configs/tcod_b2f.yaml` and
`codes/taska/configs/tcod_f2b.yaml`. Outputs go to
`codes/taska/outputs/runs/<run-id>/`.

The official examples can also be launched directly after replacing their
placeholder paths:

```bash
cd /data3/zlh/huchenhao/TCOD
trinity run --config TCOD_examples/alfworld/tcod_f2b.yaml
```

Evaluate the saved official checkpoint on ALFWorld unseen tasks:

```bash
cd /data3/zlh/huchenhao
bash codes/taska/run_student_eval_unseen.sh
```

## Native AlphaApollo TCOD (3 GPUs)

The native workflow converts the local JSONL splits to Parquet, collects
ALFWorld trajectories, scores them with the teacher, and trains with verl PPO.
It does not invoke Trinity.

| Visible GPU | Role |
| --- | --- |
| First | 30B teacher scoring |
| Second and third | 4B student rollout (vLLM TP=2) and FSDP training |

Run F2B:

```bash
cd /data3/zlh/huchenhao/AlphaApollo
source /home/edagroup/miniconda3/etc/profile.d/conda.sh
conda activate /data3/edagroup/tcod/env

export CUDA_VISIBLE_DEVICES=1,2,3
export TCOD_VARIANT=f2b
export TCOD_EXPERIMENT=f2b_3gpu

python -m alphaapollo.workflows.tcod_alfworld \
  --config examples/configs/tcod_alfworld.yaml
```

Set `TCOD_VARIANT=b2f` for B2F or `TCOD_VARIANT=vanilla` for standard
on-policy distillation. `TCOD_EXPERIMENT` selects the output directory:

```text
AlphaApollo/outputs/tcod_alfworld/<TCOD_EXPERIMENT>/
```

The config saves and evaluates every 100 updates by default. Key settings are
in `AlphaApollo/examples/configs/tcod_alfworld.yaml`: three total GPUs, two
student GPUs, rollout TP=2, 10,240-token left prompt truncation, 30 environment
steps, and teacher score micro-batch size 1.

Launch TensorBoard (replace the experiment name if needed):

```bash
/data3/edagroup/tcod/env/bin/python -m tensorboard.main \
  --logdir /data3/zlh/huchenhao/AlphaApollo/outputs/tcod_alfworld/f2b_3gpu/tensorboard \
  --host 0.0.0.0 --port 6006
```

## TCOD signal

Both versions use `teacher_log_prob - student_old_log_prob` as the token-level
distillation advantage. AlphaApollo splits each sampled trajectory into turns;
F2B expands the supervised window from early to later turns, while B2F expands
it in the opposite direction.
