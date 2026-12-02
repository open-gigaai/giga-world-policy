# HandsOn

Use the HandsOn 30 Hz world-palm EEF52 command release, including its split, prompt and camera metadata.

Run from the project root with the environment and weights described in the main [README](../../README.md).

## Data Preprocessing

```bash
python -m benchmarks.handson.data.prepare \
  --data-root /path/to/handson --output /path/to/prepared

torchrun --standalone --nproc-per-node=8 -m benchmarks.handson.cache \
  --prepared /path/to/prepared --data-root /path/to/handson \
  --base-model "$BASE_MODEL" --output /path/to/features
```

The full dataset's video features require approximately 425 GB.

## Training

```bash
bash scripts/train.sh \
  --config configs/handson.json \
  --weights "$WEIGHTS" \
  --data-dir /path/to/prepared \
  --features-dir /path/to/features \
  --output-dir outputs/handson
```

## Inference

Use the [HandsOn checkout](https://github.com/TsinghuaC3I/HandsOn/tree/c2d39af8ca294904d5b795ef50b8b49a0ce0e9fe) and a HandsOn fine-tuned export containing `transformer/` and `normalization.json`. Start the policy in the GWP06 environment:

```bash
export HANDSON=/path/to/HandsOn
python -m pip install websockets==15.0.1 'msgpack>=1.0.5'
export PYTHONPATH="$HANDSON/handson/handson/policies/vendor/openpi_client${PYTHONPATH:+:$PYTHONPATH}"
python -m benchmarks.handson.inference \
  --checkpoint /path/to/handson-export \
  --base-model "$BASE_MODEL" \
  --metadata /path/to/policy.json
```

## Evaluation

After the policy is listening, run in the HandsOn simulator environment:

```bash
cd "$HANDSON"
bash /path/to/giga_world_policy_06/benchmarks/handson/evaluate.sh \
  /path/to/results /path/to/policy.json
```

The default endpoint is `127.0.0.1:18600`. For another endpoint, set the server's `--host`/`--port` and the evaluator's `POLICY_HOST`/`POLICY_PORT`.
