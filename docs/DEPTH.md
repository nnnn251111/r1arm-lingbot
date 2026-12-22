# Independent depth analysis and future options

The current analysis path is RGB → frozen MoGe-2 → frozen LingBot-Depth-v0.5. Generated depth and comparison colors are model estimates, not calibrated sensor measurements or transparent-surface ground truth. It does not send robot commands or feed refined v0.5 depth into the current action policy.

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python scripts/depth_video.py \
  --source /path/to/episode.mcap --models "$PWD/models" \
  --output "$PWD/outputs/depth_trial01"
```

Use a new output directory. The script samples head/right-wrist views, keeps source timestamps and writes comparison media plus numeric estimates. FFmpeg must be in PATH. Run separately from training if GPU memory is shared.

## Future experiments — not implemented results

- Use MoGe-2 + LingBot-Depth-v0.5 outputs as an additional policy input.
- Use refined-depth features or losses as supervision while keeping an RGB policy at inference.
- Compare against the current RGB/existing-teacher baseline under matched data, split and runtime budgets.

The original LingBot-VLA geometry teacher checkpoint is not the independent v0.5 refinement checkpoint. Replacing it or adding depth inputs requires a new recipe, compatible preprocessing and held-out/physical evaluation. No improvement is claimed in advance.
