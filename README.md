<div align="center">

<h1>GigaWorld-Policy-0.6:<br>Learning Dexterous Manipulation from Human Videos</h1>

**GigaWorld Team**

GigaAI &nbsp; · &nbsp; Tsinghua University


[![Project Page](https://img.shields.io/badge/Project%20Page-Website-0A66C2?logo=googlechrome&logoColor=white)](https://open-gigaai.github.io/giga-world-policy/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.40739-b31b1b?style=flat&logo=arxiv)](https://arxiv.org/abs/2611.40739)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging%20Face-Model-FFD21E?style=flat)](https://huggingface.co/open-gigaai/Giga-World-Policy-0.6)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat)](LICENSE)

[Installation](#installation) &nbsp; · &nbsp; [Models](#model-download) &nbsp; · &nbsp; [Data](#data) &nbsp; · &nbsp; [Training](#training) &nbsp; · &nbsp; [Inference](#inference)

</div>

<p align="center">
  <a href="https://open-gigaai.github.io/giga-world-policy/assets/method.pdf">
    <img src="https://open-gigaai.github.io/giga-world-policy/assets/method.webp" width="100%" alt="GigaWorld-Policy-0.6: robot and human data processing, visual expert, and action expert">
  </a>
</p>

## 📰 News

🎉 **GigaWorld-Policy-0.6 code is available in this repository!**

- **[2026.12.06]** 🏆 **GigaWorld-Policy-0.6 tops the [HandsOn leaderboard](https://llltttwww.github.io/HandsOn-website/leaderboard.html)** with **23.4% overall success** and **30.8% on Core-50**! 🎉

- **[2026.11.30]** 🎉 We have released the **GigaWorld-Policy-0.6** paper on [arXiv](https://arxiv.org/abs/2611.40739). More details are available on our [project homepage](https://open-gigaai.github.io/giga-world-policy/). Pretrained weights are coming soon. Please stay tuned! ☕️

- **[2026.11.17]** 🏆 **GigaWorld-Policy-0.6 topped the [Bench2Dex leaderboard](https://bench2dex.github.io/Bench2Dex-Leaderboard/)** with a **Score of 64.64** and **51.37% success rate**! 🎉

- **[2026.07.15]** 🎉 We have released the **GigaWorld-Policy-0.5** paper on [arXiv](https://arxiv.org/abs/2607.13960). Code and usage instructions: 👉 [GigaWorld-Policy-0.5 README](https://github.com/open-gigaai/giga-world-policy/blob/giga-world-policy-0.5/README.md).

- **[2026.03.18]** 🎉 We have released the **GigaWorld-Policy** paper on [arXiv](https://arxiv.org/abs/2603.17240). Code and usage instructions: 👉 [GigaWorld-Policy README](https://github.com/open-gigaai/giga-world-policy/blob/giga-world-policy-0/Readme.md).

<a id="installation"></a>

## 🛠️ Installation

### 1. Create Conda Environment

```bash
git clone https://github.com/open-gigaai/giga-world-policy.git giga_world_policy_06
cd giga_world_policy_06
conda create -n gwp06 python=3.11 -y
conda activate gwp06
```

### 2. Install Dependencies

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt --index-url https://pypi.org/simple
python -m pip install --no-deps --no-build-isolation -e third_party/giga-train
python -m pip install --no-deps --no-build-isolation -e third_party/giga-datasets
python -m pip install --no-deps --no-build-isolation -e third_party/giga-models
```

<a id="model-download"></a>

## 📦 Model Download

Pretrained weights are not yet publicly available. Please stay tuned! 🤗

<details>
<summary><b>Download commands (available after the weights are released)</b></summary>

```bash
export WEIGHTS=./weights/Giga-World-Policy-0.6
export BASE_MODEL=./weights/Wan2.2-TI2V-5B
hf download open-gigaai/Giga-World-Policy-0.6 --local-dir "$WEIGHTS"
hf download Wan-AI/Wan2.2-TI2V-5B \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include "Wan2.2_VAE.pth" "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" \
  --local-dir "$BASE_MODEL"
```

</details>

<a id="data"></a>

## 📊 Data

The default recipe reads NPZ training windows listed in `manifest.json`.

<details>
<summary><b>Sample format and manifest</b></summary>

| Field | Format |
| --- | --- |
| `images` | RGB `uint8 [5,H,W,3]` or float `[5,3,H,W]` in `[-1,1]` |
| `state` | Normalized float `[1,94]` |
| `action` | Normalized float `[32,94]` |
| `action_dim_mask` | Boolean `[94]` |
| `prompt` | Unicode scalar |

Use the [action representation](world_action_model/transforms/action_contract94.py) and [slot layout and normalization](world_action_model/transforms/norm_contract94.py) with the corresponding robot statistics. State/actions must be in `[-1,1]`, with inactive slots zero. Image H/W must be multiples of 32 and match the recipe's `image_size`.

**Manifest example**

```json
{
  "format": "gwp06-npz-v1",
  "action_metadata": {
    "format_version": 1,
    "action_dim": 94,
    "action_representation": "relative_eef_or_joint",
    "relative_norm_mode": "empirical",
    "action_horizon": 32,
    "normalization": "robot_quantile",
    "include_auxiliary_arm_joints": false
  },
  "samples": [
    {"path": "samples/000000.npz", "size": 123456, "md5": "<full-file MD5>"}
  ]
}
```

</details>

Other formats can register a Dataset and transforms in the training configuration. Benchmark adapters: [Bench2Dex](benchmarks/bench2dex/README.md), [HandsOn](benchmarks/handson/README.md).

<a id="training"></a>

## 🚀 Training

```bash
bash scripts/train.sh \
  --config configs/train.json \
  --weights "$WEIGHTS" \
  --base-model "$BASE_MODEL" \
  --data-dir /path/to/data \
  --output-dir outputs/train
```

Set batch size, training length and optimizer settings in the recipe. For multi-node training, set `NNODES`, `NODE_RANK`, `GPUS_PER_NODE` and `MASTER_ADDR`, then run once per node. Add `--resume /path/to/checkpoint` to restore a complete training checkpoint.

<a id="inference"></a>

## 🤖 Inference

Run action inference with a pretrained model:

```bash
bash scripts/inference.sh \
  --weights "$WEIGHTS" \
  --base-model "$BASE_MODEL" \
  --input observation.npz \
  --output actions.npz
```

For a fine-tuned model, replace `--weights` with `--checkpoint /path/to/checkpoint`.

Input NPZ: `image` (float `[3,H,W]`, `[-1,1]`, H/W multiples of 32), `state` (normalized `[1,94]`), `action_mask` (boolean `[94]`), and `prompt` (Unicode scalar). Output: normalized `action` `[32,94]`.

Benchmark inference: [Bench2Dex](benchmarks/bench2dex/README.md#offline-inference), [HandsOn](benchmarks/handson/README.md#inference).

## 📄 License

[Apache-2.0](LICENSE). Third-party notices are retained in [third_party/NOTICE.md](third_party/NOTICE.md).
