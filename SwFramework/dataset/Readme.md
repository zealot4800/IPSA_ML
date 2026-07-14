# SwFramework Dataset

The dataset files here are pandas pickle files. They are not CSV files and they
are not pieces that should be concatenated. Pick one dataset folder and one
`p` view for an experiment.

## Configure Dataset Usage

Edit `SwFramework/config/config.yaml`.

To list datasets:

```yaml
mode: list
```

To inspect one dataset:

```yaml
mode: inspect

dataset:
  name: CIC-IDS-2018-PCAPS1-f10
  packet_view: 1
```

To train the MLP:

```yaml
mode: train

dataset:
  name: CIC-IDS-2018-PCAPS1-f10
  packet_view: 1
```

Then run:

```bash
python3 SwFramework/main.py
```

No command-line arguments are needed.

## What The `p` Files Mean

- `dataset_df_p0.pkl`: packet-level rows.
- `dataset_df_p1.pkl`: first flow/window summary only. Good for quick testing.
- `dataset_df_p2.pkl` to `dataset_df_p9.pkl`: progressively more cumulative
  window rows.
- `dataset_df_p1024.pkl`: phase-based version. This uses `Phase` instead of
  `Window`.

For normal experiments, use `p1` first. Use larger `p` values only after the
code works, because several files are hundreds of MB or more.

## Pickle Structure

Each pickle loads as a dict:

```python
import pandas as pd

obj = pd.read_pickle("SwFramework/dataset/CIC-IDS-2018-PCAPS1-f10/dataset_df_p1.pkl")

train_df = obj["ungrouped_train_df"]
test_df = obj["ungrouped_test_df"]
```

Use `Label` as the target. Drop non-feature columns from model inputs:

```yaml
drop_columns:
  - Label
  - Flow ID
  - Window
  - Phase
  - Packet
```
