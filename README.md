# DataPlaneML

DataPlaneML trains and selects integer MLP classifiers, compiles the selected model into IPSA dataplane configuration, and provides a Vitis HLS integration path for the Alveo U55C.

## Components

- [`SwFramework/`](SwFramework/README.md): preprocessing, training, pruning, power-of-two QAT, model selection, export, and software inference.
- [`HwFramework-IPSA/`](HwFramework-IPSA/README.md): IPSA compiler, behavioral dataplane, controller, and model deployment.
- [`HwFramework-IPSA/hw-u55c/`](HwFramework-IPSA/hw-u55c/README.md): existing U55C streaming shell and configurable FPGA MLP primitive.

## Quick start

```bash
python3 -m pip install -r SwFramework/requirements.txt
python3 SwFramework/main.py
```

Selected packages are written to `SwFramework/outputs/<dataset>/<run_id>/`. Hardware compilation and loading commands are documented in the corresponding hardware READMEs.

FPGA synthesis and board execution require the AMD/Xilinx Vitis, XRT, U55C platform, and an available device. Source integration alone does not establish timing closure or hardware correctness.

Licensed under the [Apache License 2.0](LICENSE).
