# SwFramework

## Configuration

Configuration is split by responsibility:

- `config/defaults.yaml`: shared paths, partition policy, preprocessing, training, pruning, QAT, numerical, selection, output, and runtime settings.
- `config/datasets/cicids.yaml`, `darknet.yaml`, and `qos.yaml`: dataset paths, task, features, target, exclusions, and label mapping.
- `config/target.yaml`: provisional software hardware-approximation capacity and timing parameters.
- `config/software_primitives.json`: versioned primitive definitions; it is not duplicated in YAML.

`defaults.yaml` lists the dataset profiles to run. For each task the loader recursively applies shared defaults, then the dataset profile, then the selected target profile. Mappings merge recursively and lists replace earlier lists completely. Unknown or misplaced keys are rejected. Relative paths are resolved from `SwFramework/`; absolute user paths are accepted.

The supplied values preserve the mandatory training → structural pruning → fine-tuning → integer-aware power-of-two QAT → primitive execution → resource-aware selection → export workflow. Existing train, validation, and held-out test Parquet partitions are preserved. No stage-skipping setting is provided.

Run all configured tasks:

```bash
python3 -m pip install -r SwFramework/requirements.txt
python3 SwFramework/main.py
```

Set `mode` in `defaults.yaml` to `list` to show partition sizes or `inspect` to show schemas without training.

## Outputs and inference

New packages use `outputs/<dataset>/<run_id>/`. A UTC timestamp plus a short random suffix is generated when `output.run_id` is null, preventing accidental overwrite. Existing models and results are not renamed.

Each selected package contains:

```text
graph.json
params.npz
preprocess.json
primitives.json
config.yaml
```

`graph.json` plus `params.npz` is the final optimized model representation, so a duplicate `model.keras` parameter copy is intentionally not written. Architecture, class mapping, optimization provenance, numerical semantics, and analytical target costs live inside the package instead of its filenames.

```python
import sys
sys.path.insert(0, "SwFramework/src")

from infer import predict

labels = predict("SwFramework/outputs/darknet/<run_id>", records)
labels, probabilities = predict(
    "SwFramework/outputs/darknet/<run_id>", records, probabilities=True
)
```

`records` is a pandas DataFrame or list of dictionaries containing the configured source features. Probabilities are computed on the host; dataplane decisions use the exported integer logits.
