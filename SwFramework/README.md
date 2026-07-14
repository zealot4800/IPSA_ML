# SwFramework

SwFramework trains an MLP on the preprocessed pickle datasets under
`SwFramework/dataset`.

## Workflow

All runtime settings are controlled from:

```text
SwFramework/config/config.yaml
```

Run the framework with no command-line arguments:

```bash
python3 SwFramework/main.py
```

## Main Config Fields

```yaml
mode: train
```

Supported modes:

- `list`: print available dataset folders and `p` views.
- `inspect`: read the configured dataset and print shape, columns, labels, and sample rows.
- `train`: train the MLP on the configured dataset.
- `export_manifest`: export the saved `.keras` model to the JSON format consumed by `MlCompiler`.

Dataset selection:

```yaml
dataset:
  name: CIC-IDS-2018-PCAPS1-f10
  packet_view: 1
```

This reads:

```text
SwFramework/dataset/CIC-IDS-2018-PCAPS1-f10/dataset_df_p1.pkl
```

Training settings:

```yaml
training:
  epochs: 10
  batch_size: 64
  validation_split: 0.2
  hidden_layers:
    - units: 64
      activation: relu
      dropout: 0.2
    - units: 32
      activation: relu
      dropout: 0.2
```

## Dataset Columns

The target column is `Label`.

The configured metadata columns are dropped from MLP inputs:

```yaml
drop_columns:
  - Label
  - Flow ID
  - Window
  - Phase
  - Packet
```

## Dependencies

Install dependencies before training:

```bash
python3 -m pip install -r SwFramework/requirements.txt
```

TensorFlow is required only for `mode: train`.

## Export For Hardware

After training, set:

```yaml
mode: export_manifest
```

Then run:

```bash
python3 SwFramework/main.py
```

For the default config this writes:

```text
SwFramework/saved_models/manifests/CIC-IDS-2018-PCAPS1-f10_p1_mlp_manifest.json
```

Pass that manifest into the hardware compiler:

```bash
HwFramework-IPSA/build/bin/ml_compiler \
  SwFramework/saved_models/manifests/CIC-IDS-2018-PCAPS1-f10_p1_mlp_manifest.json \
  HwFramework-IPSA/sw-src/tables
```

That updates:

```text
HwFramework-IPSA/sw-src/tables/metadata_context.json
HwFramework-IPSA/sw-src/tables/processor.json
```
