<div align="center">

# LingBot Geometry-Aware Manipulation

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Training-PyTorch%20%2F%20FSDP-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LoRA](https://img.shields.io/badge/Adaptation-LoRA%20%2B%20Teachers-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white)

**R1Arm adaptation of LingBot-VLA with geometry/video teachers for transparent-object manipulation research.**

[Getting Started](#getting-started) · [Usage](#usage) · [Training](docs/TRAINING.md) · [Validation](reports/VALIDATION.md)

![Training and depth-analysis workflow](assets/workflow.svg)

</div>

## About the Project

This project prepares a LingBot-VLA training workflow for placing an eyebrow pencil into the second tier of a transparent acrylic box. It brings together audited R1Arm demonstrations, the right-arm slot/camera mapping, LoRA configuration and the model's existing geometry/video distillation teachers.

A separate frozen MoGe-2 → LingBot-Depth-v0.5 pipeline visualizes estimated depth for the head and wrist cameras. Feeding these refined depth outputs into policy training is a **future experimental option**; it is not enabled in the current recipe.

| Component | Completed work |
| --- | --- |
| Demonstrations | 30 episodes / 14,262 frames audited; measured-state and final motor-target labels checked |
| Robot adaptation | 8-D right arm + gripper, head/right-wrist RGB, missing slots/camera masked |
| Training preparation | LoRA r16/alpha32, existing depth/video teachers, two-GPU FSDP recipe |
| Checks | Short optimizer runs, teacher losses, learning-rate parity and exact adapter reload checks |
| Depth analysis | Frozen MoGe-2 + LingBot-Depth-v0.5 comparison; estimated depth is not ground-truth distance |

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Policy | LingBot-VLA v2 integration in LeRobot, PyTorch, PEFT/LoRA |
| Teachers | MoGe-2, original LingBot-VLA geometry teacher, video teacher |
| Analysis | LingBot-Depth-v0.5, OpenCV, FFmpeg |
| Data | MCAP, LeRobot v3, head/right-wrist RGB at 30 Hz |

## Getting Started

### Prerequisites

Linux, Python 3.12, NVIDIA GPU/CUDA and FFmpeg. The documented training recipe uses two GPUs and batch 8 per rank. Supply your own converted demonstrations, base model, tokenizer and teacher weights. The repository contains source and configuration, without data or weights.

### Installation

```bash
git clone https://github.com/nnnn251111/r1arm-lingbot.git
cd r1arm-lingbot
cp .env.example .env
```

Install the bundled compatible source packages using [Getting Started](docs/GETTING_STARTED.md), then prepare the models listed in [Models](models/README.md).

## Configuration

| Entry | Purpose |
| --- | --- |
| [`configs/train_50k_noeval.json`](configs/train_50k_noeval.json) | Current 50k-step recipe, 2k warmup, peak LR 5e-5, no training-time evaluation |
| [`scripts/train_entry.py`](scripts/train_entry.py) | Exact registered warmup/cosine scheduler |
| [`scripts/env.sh`](scripts/env.sh) | Explicit compatible LeRobot and depth source paths |
| [`scripts/convert_mcap.py`](scripts/convert_mcap.py) | MCAP conversion with action/state and image checks |

State uses measured joints/gripper; action uses `q_motor_target + hand_cmd`. The original geometry teacher and independent v0.5 depth-refinement model are different assets. See [training and data contract](docs/TRAINING.md).

## Usage

```bash
source scripts/env.sh
python scripts/convert_mcap.py --help
```

Follow [training commands](docs/TRAINING.md) after editing the configuration and preparing local assets. The [depth analysis guide](docs/DEPTH.md) produces a separate RGB/depth comparison without robot execution.

## Results and Roadmap

Historical checks include 612 adapter tensors reloaded exactly and approximately 20.35M trainable parameters. They establish preparation and short-run behavior, not convergence or transparent-object task success. See [validation scope](reports/VALIDATION.md).

- [x] Audit the demonstrated task and preserve physical action semantics.
- [x] Prepare teacher-assisted LoRA training and frozen depth visualization.
- [ ] Complete long-run training and physical-robot task evaluation.
- [ ] Explore MoGe-2 + LingBot-Depth-v0.5 outputs as policy inputs or supervision, with matched baselines.

## License and Acknowledgments

Project additions use [Apache-2.0](LICENSE). Bundled sources and weights retain their respective licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).

Built on [R1-7A](https://github.com/unitreerobotics/R1-7A), [LeRobot](https://github.com/huggingface/lerobot), [LingBot-VLA](https://github.com/Robbyant/lingbot-vla-v2), [MoGe](https://github.com/microsoft/MoGe) and [LingBot-Depth](https://github.com/Robbyant/lingbot-depth).
