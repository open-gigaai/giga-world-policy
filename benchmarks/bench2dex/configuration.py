"""Prepare Bench2Dex task manifests and robot normalization."""
import copy
import hashlib
import json
import math
from pathlib import Path

from scripts.prepare import validate_seed_policy, register, repo_path


def dataset_roots(config, data_dir):
    preparation = config.get("preparation", {})
    names = preparation.get("dataset_names", [])
    roots = [Path(data_dir) / name for name in names] if names else [Path(data_dir)]
    for path in roots:
        if not (path / "meta/info.json").is_file():
            raise FileNotFoundError(f"Missing LeRobot metadata: {path / 'meta/info.json'}")
    return roots


def _input_contract(config, dataset, registry, sampler, world_size):
    def digest(value):
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    sources = []
    for meta in dataset._metas:
        root = meta["path"].resolve()
        files = []
        for index, path in sorted(meta["episode_files"].items()):
            stat = path.stat()
            files.append([index, str(path.relative_to(meta["path"])),
                          stat.st_size, stat.st_mtime_ns])
        sources.append(dict(path=str(root), metadata=digest({
            "info": meta["info"], "episodes": meta["episodes"],
            "tasks": meta.get("task_lookup", {}), "files": files})))
    windows = []
    for source, episode, count, valid in dataset._records:
        valid_hash = None if valid is None else hashlib.sha256(valid.read_bytes()).hexdigest()
        windows.append([source, episode, count, valid_hash])

    loader = copy.deepcopy(config["dataloaders"]["train"])
    data, transform = loader["data_or_config"], loader["transform"]
    # Generated aliases and cache paths change when resuming into a new output.
    for key in ("manifest_path", "data_path", "data_paths", "metadata_cache_path",
                "metadata_cache_policy", "video_index_cache_path", "prompt_contract"):
        data.pop(key, None)
    transform.pop("robot_norm_map", None)
    return {
        "benchmark": "bench2dex", "world_size": world_size,
        "dataset": {"sources": sources, "windows": len(dataset),
                    "task_sizes": list(dataset.task_sizes), "window_index": digest(windows)},
        "prompts": digest(dataset.prompt_contract),
        "robot_norms": None if registry is None else digest(registry.norms),
        "sampler": {"samples_per_epoch": len(sampler)},
        "recipe": {"dataloader": loader,
                   "models": {key: value for key, value in config["models"].items()
                              if key not in ("pretrained_dir", "base_model_dir")},
                   "optimizers": config["optimizers"], "schedulers": config["schedulers"],
                   "train": {key: value for key, value in config["train"].items()
                             if key not in ("resume", "checkpoint_root", "checkpoint_dir")}},
    }


def prepare(config, data_dir, weights, output, attempt, world_size, base_model_dir,
            *, features_dir=None):
    """Prepare metadata and normalization once on the main process."""
    validate_seed_policy(config)
    if features_dir is not None:
        raise ValueError('This training recipe does not accept --features-dir')
    from world_action_model.models.weights import read_transformer_config
    register(config)
    config = copy.deepcopy(config)
    train = config["train"]
    if (train.get("max_epochs", 0) > 0) == (train.get("max_steps", 0) > 0):
        raise ValueError("Choose positive max_epochs or max_steps, not both")
    output, attempt = Path(output), Path(attempt)
    attempt.mkdir(parents=True, exist_ok=True)
    roots = dataset_roots(config, data_dir)
    read_transformer_config(weights)
    config["project_dir"] = str(output)
    config["models"]["pretrained_dir"] = str(weights)
    config["models"]["base_model_dir"] = str(base_model_dir)
    loader = config["dataloaders"]["train"]
    data, transform = loader["data_or_config"], loader["transform"]
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    collection = config.get("preparation", {}).get("source_collection")
    if collection:
        if Path(collection).name != collection:
            raise ValueError("source_collection must be a directory name")
        aliases = cache / collection
        aliases.mkdir(exist_ok=True)
        for source in roots:
            target = aliases / source.name
            if target.is_symlink():
                if target.resolve() != source.resolve():
                    raise ValueError(f"Existing data alias targets different data: {target}")
            elif target.exists():
                raise FileExistsError(target)
            else:
                target.symlink_to(source.resolve(), target_is_directory=True)
        paths = [aliases / path.name for path in roots]
    else:
        paths = roots
    manifest = attempt / "datasets.txt"
    manifest.write_text("".join(str(path.absolute()) + "\n" for path in paths))
    data["manifest_path"] = str(manifest)
    data.pop("data_path", None)
    data.pop("data_paths", None)
    data["metadata_cache_path"] = str(attempt / "metadata.json.gz")
    data["metadata_cache_policy"] = "read"
    if data.get("video_decode_mode") == "indexed":
        data["video_index_cache_path"] = str(cache / "video_indices")
    for key in ("prompt_contract",):
        if data.get(key):
            data[key] = str(repo_path(data[key]).resolve())
    for key in ("robot_norm_map",):
        if transform.get(key):
            transform[key] = str(repo_path(transform[key]).resolve())
    registry = None
    if transform.get("robot_norm_map"):
        from .normalization import RobotNormRegistry
        registry = RobotNormRegistry(
            transform["robot_norm_map"], missing_policy=transform.get("missing_robot_norm", "error"),
            action_mode=transform.get("action_mode", "absolute"),
            relative_norm_mode=transform.get("relative_norm_mode", "derived_bounds"))
        registry.validate_paths(paths)
    from giga_datasets import load_dataset
    dataset_config = copy.deepcopy(data)
    dataset_config.update(decode_video=False, metadata_cache_policy="build")
    dataset = load_dataset(dataset_config)
    try:
        if registry:
            for meta in dataset._metas:
                registry.mapping(meta["path"], meta["info"])
        from giga_train import build_sampler
        batch = loader["batch_size_per_gpu"] * world_size * train["gradient_accumulation_steps"]
        sampler = build_sampler(loader["sampler"], dataset=dataset, batch_size=batch)
        train["finite_epoch_loader"] = not getattr(sampler, "infinite", False)
        epoch_steps = math.ceil(len(sampler) / batch)
        total_steps = train.get("max_steps", 0) or train["max_epochs"] * epoch_steps
        if epoch_steps < 1 or total_steps < 1:
            raise ValueError("Training schedule must contain at least one update")
        config["input_contract"] = _input_contract(config, dataset, registry, sampler, world_size)
        reader = {"windows": len(dataset), "task_sizes": getattr(dataset, "task_sizes", None),
                  "samples_per_epoch": len(sampler), "global_batch": batch,
                  "updates_per_epoch": epoch_steps, "total_updates": total_steps}
    finally:
        dataset.close()
    return config, reader
