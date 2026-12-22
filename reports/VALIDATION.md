# Validation scope

Historical source checks covered 30 episodes / 14,262 frames, 30 Hz head/right-wrist video, full scalar action/state parity and sampled video decoding. Reported train/held-out split: 27/3 episodes. Raw outcomes were unknown, so these are integrity checks rather than successful-task labels.

The source checks reported full teacher-assisted batch-8 short runs, finite teacher losses, learning-rate schedule parity and exact reload of 612 adapter tensors. Larger tested batches hit OOM. The included `source/` reports preserve selected evidence; the 20k configuration check and OOM diagnosis are historical, not the current 50k recipe.

The release keeps the current 50k/no-training-time-evaluation configuration, externalizes paths, and distinguishes the original training teacher from independent v0.5 depth analysis. Current publication checks are in `PUBLICATION_CHECKS.md`.

No new long training, convergence, optimizer-resume, transparent-depth accuracy or physical-task-success result is claimed. Depth-assisted policy training with the independent v0.5 model remains future work.
