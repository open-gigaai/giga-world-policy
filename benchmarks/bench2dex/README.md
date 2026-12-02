# Bench2Dex

## Data

Source data: [demonstrations](https://huggingface.co/datasets/Bench2Dex/teleopdata), [assets](https://huggingface.co/datasets/Bench2Dex/Assets), [setup](https://github.com/Bench2Dex/Bench2Dex).

Use 26 converted `task_XX/` datasets in LeRobot v2.1 format at 20 Hz.

- `observation.state` and `action`: absolute EEF poses in the `cam_stereo_left` optical frame; position in meters, rot6d as the first two rotation-matrix columns, and finger angles in radians.
- Views: `cam_stereo_left`, `cam_wrist_left`, `cam_wrist_right`.
- Retain feature names in `meta/info.json` and synchronized videos.

## Training

Use the environment and weights from the main [README](../../README.md).

```bash
bash scripts/train.sh \
  --config configs/bench2dex.json \
  --weights "$WEIGHTS" \
  --base-model "$BASE_MODEL" \
  --data-dir /path/to/bench2dex_camera_eef_lerobot_v21 \
  --output-dir outputs/bench2dex
```

## Offline inference

```bash
python -m benchmarks.bench2dex.inference \
  --base-model /path/to/Wan2.2-TI2V-5B \
  --checkpoint /path/to/checkpoint \
  --dataset /path/to/bench2dex_camera_eef_lerobot_v21/task_08 \
  --output prediction.npz
```

`--index` selects a dataset window (default: `0`). For the pretrained model, replace `--checkpoint` with `--weights /path/to/Giga-World-Policy-0.6`.

Output: 32 absolute EEF/finger targets in the input camera frame and units.
