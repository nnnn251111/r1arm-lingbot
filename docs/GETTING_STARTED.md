# Getting started

Run from the repository root. The included LeRobot integration is pinned to the recorded source revision; an arbitrary PyPI LeRobot release may not contain the same LingBot interfaces.

## Isolated environment

The source runtime used Python 3.12, Torch 2.7.1/CUDA 12.6, TorchVision 0.22.1, Transformers 5.22.2, PEFT 0.22.0, Xformers 0.0.31 and TorchCodec 0.5. See `reports/source/runtime_versions.json` for historical versions.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu126
uv pip install -e 'third_party/lerobot[training,lingbot_vla_v2,peft-dep]' \
  'transformers==5.22.2' 'peft==0.22.0' 'torchcodec==0.5' mcap opencv-python-headless
uv pip install -e third_party/lingbot-depth
source scripts/env.sh
```

Installing the depth package also resolves its declared Xformers requirement. Keep Torch/TorchVision/Xformers/TorchCodec versions mutually compatible and install system FFmpeg. The above is the source-compatible installation route, not a clean-machine GPU certification from this release.

## Assets and configuration

Copy `.env.example` to `.env`, obtain the models listed in `models/README.md` and edit `configs/train_50k_noeval.json`. Paths in that recipe are relative to the repository root, where the training launcher runs. The template includes the historical 27 training / 3 held-out episode split: replace it for your own data.

No trained LoRA weights, optimizer state or demonstration videos are included. Follow [Training](TRAINING.md) only after conversion/audit checks pass.
