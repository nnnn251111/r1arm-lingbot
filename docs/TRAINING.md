# Data and training

## Contract

State is seven measured right-arm joint positions plus measured gripper. Action is the recorded final `q_motor_target` plus `hand_cmd`, in 8-D. The source data showed q_purpose and final motor targets differ; they are not interchangeable labels.

Head RGB maps to `camera_top`, right-wrist RGB to `camera_wrist_right`. Missing left wrist and unrecorded body slots remain masked. Both RGB views enter the action policy; the existing teacher recipe distills the configured view. Teachers are frozen and not optimized.

## Convert and audit

```bash
source scripts/env.sh
python scripts/convert_mcap.py --help
export R1ARM_MCAP_DIR=/path/to/source_mcap
python scripts/audit.py
```

Use the converter's explicit input/output arguments and a new output directory. `audit.py` writes into ignored `reports/runs/`. `validate_data.py` compares the local `data/` conversion to the generated source audit; its source recipe expects 30 episodes and should be adapted deliberately for a different dataset.

## Current recipe

`configs/train_50k_noeval.json` uses 50,000 steps, warmup 2,000, peak LR 5e-5 and cosine decay to 5e-6. Batch is 8 per rank, global 16, workers 4 per rank, LoRA r16/alpha32, two-GPU FSDP, save interval 2,000. Training-time evaluation is disabled. Keep `scripts/train_entry.py` to register the tested `pi05_cosine` scheduler.

```bash
bash scripts/train_50k_noeval.sh
```

Inspect data/model paths and the 27/3 episode split first. The launcher preserves offline model access and foreground logging. It does not silently fetch missing model weights.

```bash
bash scripts/resume.sh /path/to/complete/checkpoint/pretrained_model
```

Only resume a complete checkpoint with its train configuration and training state. Adapter reload was checked historically; complete optimizer-state resume was not exercised in those checks. Do not describe it as verified recovery.

## Interpretation

Approximately 20.35M parameters were trainable in the audited source recipe: understanding/action attention LoRA plus action routers. Retain the recorded trainable-module checks. A short run with finite teacher losses does not establish final task success, and a converted demonstration with unknown outcome is not automatically a successful demonstration.
