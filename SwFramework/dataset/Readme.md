# Datasets

Place each dataset in its configured directory with the existing fixed partitions:

```text
dataset/
├── ids_traffic/{train,validation,test}.parquet
├── tor_vpn_traffic/{train,validation,test}.parquet
└── qos_traffic/{train,validation,test}.parquet
```

The corresponding profiles are in `SwFramework/config/datasets/`:

- `cicids.yaml`: CICIDS multiclass attack classification using target `label`.
- `darknet.yaml`: CICDarknet four-class traffic classification using target `network_type`.
- `qos.yaml`: application-category classification using target `category` and its explicit feature list.

Parquet schemas must contain the configured target and feature columns. Training statistics are learned from `train.parquet` only; validation is used for model selection, and `test.parquet` remains held out until final evaluation. Do not mix or regenerate these partitions during a normal run.
