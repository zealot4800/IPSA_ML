# SwFramework

Each active profile reads three Parquet files from its directory under `SwFramework/dataset`.

| Dataset | Profile | Directory |
| --- | --- | --- |
| CICIDS 2017 | `cicids_2017` | `IDS/cicids_2017/` |
| UNSW-NB15 | `unsw_nb15` | `IDS/unsw_nb15/` |
| CIC-ISCX Non VPN | `cic_iscx_non_vpn` | `ETC/cic-iscx/` |
| VNAT Non VPN | `vnat_non_vpn` | `ETC/vnat/` |
| CIC IoT | `cic_iot` | `IDC/cic_iot/` |
| UNSW HomeNet | `unsw_homenet` | `IDC/unsw_homenet/` |

The loader uses the existing `train.parquet`, `validation.parquet`, and `test.parquet` files as the three partitions. Run the following commands from the repository root to inspect and train the Non VPN profiles.

```bash
python -m pip install -r SwFramework/requirements.txt
python SwFramework/main.py --mode list
python SwFramework/main.py --mode inspect --dataset cic_iscx_non_vpn --dataset vnat_non_vpn
python SwFramework/main.py --mode run --dataset cic_iscx_non_vpn --dataset vnat_non_vpn
```

Both Non VPN profiles use 24 features per window to summarize packet counts, lengths, directions, and interarrival times. Capture, flow, and source-row identifiers are available for auditing and excluded from the model inputs.

The IDC profiles predict the supplied `Type` label. CIC IoT has three device categories and UNSW HomeNet has 24. The profiles exclude device names, network addresses, capture identifiers, and absolute timestamps from the model inputs. The supplied partitions are used as provided.

```bash
python SwFramework/main.py --mode inspect --dataset cic_iot --dataset unsw_homenet
python SwFramework/main.py --mode run --dataset cic_iot --dataset unsw_homenet
```

## Training and export

Start with [`run_task` in search.py](src/search.py) to follow one dataset through the pipeline.

1. [config.py](src/config.py) loads the defaults, dataset profile, and hardware limits. [data.py](src/data.py) streams the three supplied partitions. [preprocess.py](src/preprocess.py) learns feature transformations and label mappings from training rows only.
2. [model.py](src/model.py) trains each ReLU MLP. [prune.py](src/prune.py) removes low-scoring neurons, and [qat.py](src/qat.py) trains the smaller models with power-of-two weights.
3. [cost.py](src/cost.py) estimates resource use and runs integer inference. Among feasible models within 0.5 percentage points of the best validation accuracy by default, the search selects the lowest normalized cost.
4. [export.py](src/export.py) writes a temporary package. [infer.py](src/infer.py) reloads it and checks its integer logits against the selected model on the test partition. The package is published only after this check passes.

Packages are written to `SwFramework/outputs/<dataset>/<run_id>/` for [IPSA compilation](../HwFramework-IPSA/sw-src/MlCompiler/README.md) and [U55C execution](../HwFramework-IPSA/hw-u55c/README.md).

For older custom profiles, remove the `split` section and `training.dropout`. The Parquet files define the partitions, and the supported MLP uses no dropout.
