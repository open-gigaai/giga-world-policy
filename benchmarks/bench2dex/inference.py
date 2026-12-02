"""Run offline inference on one valid Bench2Dex LeRobot observation."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", help="GWP06 model directory or Hugging Face repository ID")
    parser.add_argument("--base-model", required=True, help="Wan2.2-TI2V-5B directory or repository ID")
    parser.add_argument("--checkpoint", help="Fine-tuned model directory or repository ID; overrides --weights")
    parser.add_argument("--dataset", type=Path, required=True, help="One task_XX directory")
    parser.add_argument("--index", type=int, default=0, help="Index among valid dataset windows")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.weights and not args.checkpoint:
        parser.error("Provide --weights or --checkpoint")
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np
    from world_action_model.datasets.lerobot_v21_dataset import LeRobotV21Dataset
    from scripts.inference import GWPPolicy
    from benchmarks.bench2dex.adapter import Bench2DexAdapter, CAMERAS
    adapter = Bench2DexAdapter(args.dataset)
    dataset = LeRobotV21Dataset(data_path=str(args.dataset), image_offsets=[0],
        image_keys=list(CAMERAS), load_t5_embeddings=False, metadata_scan_workers=1,
        skip_non_v21=False, missing_view_policy="error")
    try:
        if not 0 <= args.index < len(dataset):
            raise IndexError(args.index)
        sample = dataset._get_data(args.index)
        if sample["task"] != adapter.prompt:
            raise ValueError("Dataset task differs from the official scene prompt")
        images = {camera: sample["observation.images." + logical][0]
                  for logical, camera in CAMERAS.items()}
        observation, anchor = adapter.encode(sample["state_fields"]["observation.state"], images)
    finally:
        dataset.close()
    policy = GWPPolicy(args.weights, base_model_dir=args.base_model,
                       checkpoint=args.checkpoint, device=args.device,
                       steps=args.steps, seed=args.seed)
    adapter.validate_policy(policy)
    normalized = policy.predict(**observation)
    physical = adapter.decode(normalized, anchor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, action=physical, normalized_action=normalized,
            action_names=np.asarray(adapter.info["features"]["action"]["names"]),
            coordinate_frame=np.asarray("cam_stereo_left_optical"))
    print(f"Saved physical Camera EEF actions {physical.shape} to {args.output}")


if __name__ == "__main__":
    main()
