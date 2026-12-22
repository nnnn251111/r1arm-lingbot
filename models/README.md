# External model assets

| Asset | Publisher | Local path used by the recipe |
| --- | --- | --- |
| LingBot-VLA v2 base | https://huggingface.co/robbyant/lingbot-vla-v2-6b | `models/lingbot_vla_v2_base/` |
| Qwen tokenizer/processor | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct | `models/Qwen3-VL-4B-Instruct/` |
| MoGe-2 | https://huggingface.co/microsoft/moge-2-vitb-normal | `models/moge-2-vitb-normal/model.pt` |
| Original depth/video teachers | `depth/` and `dino_video/` in the LingBot-VLA v2 model repository | `models/lingbot-vla-v2-teachers/` |
| Independent depth refinement | https://huggingface.co/robbyant/lingbot-depth-pretrain-vitl-14-v0.5 | `models/lingbot-depth-v0.5/model.pt` |

The old `Ruicheng/moge-2-vitb-normal` repository states that weights moved to Microsoft. Download to the configured local paths before offline training; do not rely on the historical automatic fallback ID in the compatible source snapshot.

MoGe source code and pretrained weight licenses are different: the current publisher lists CC BY-NC-SA 4.0 for the weights. Review [the current model card](https://huggingface.co/microsoft/moge-2-vitb-normal), upstream dataset notices and the other models' terms. Record downloaded revisions/checksums. No weights or private LoRA adapters are included in Git.
