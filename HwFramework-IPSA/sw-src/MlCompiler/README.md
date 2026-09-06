# MlCompiler

`ml_compiler` consumes one selected `SwFramework` package directory. The package must contain `graph.json` and `params.npz` in software graph schema `3.0.0`. It reads feature order, dimensions, power-of-two weight codes, integer biases, scales, widths, rounding/saturation, and classification semantics without changing them.

The behavioral target is [target.json](../../target.json). Its timing is intentionally unknown: successful compilation means that the behavioral processor, parameter, and metadata capacities fit, not that an FPGA implementation is feasible.

```bash
cmake -S HwFramework-IPSA -B HwFramework-IPSA/build
cmake --build HwFramework-IPSA/build --target ml_compiler ctrl_init_dataplane -j

HwFramework-IPSA/build/bin/ml_compiler \
  SwFramework/outputs/<dataset>/<run-id> \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/target.json
```

The output remains controller-compatible: `metadata_context.json` contains model I/O metadata and neuron contexts, while `processor.json` contains only active model processors. Merge these over an existing forwarding configuration, leaving unused/reserved processors intact:

```bash
python3 HwFramework-IPSA/scripts/merge_neuron_tables.py \
  --base HwFramework-IPSA/build/classifier_ipbm.json \
  --overlay HwFramework-IPSA/build/model-overlay/metadata_context.json \
  --overlay HwFramework-IPSA/build/model-overlay/processor.json \
  --output HwFramework-IPSA/build/model_dataplane.json
```

Stop inference traffic before loading the complete merged configuration, then use the existing controller:

```bash
HwFramework-IPSA/build/bin/ctrl_init_dataplane HwFramework-IPSA/build/model_dataplane.json
```

Inputs are already-preprocessed signed 16-bit integers in the exact `model_io.input.feature_order` order, packed most-significant bit first into the configured input metadata header. The final metadata header contains one unsigned 16-bit class index; `model_io.prediction.class_mapping` defines its label. The compiler rejects unsupported operations, unsafe widths/shifts, input splitting, cross-block argmax, or capacity overflow instead of approximating them.

For ordinary evaluation with real quantized vectors, put one comma- or whitespace-separated vector per line and pass it while loading. The controller sends each vector through the configured IPSA `Pipeline` and prints one class index per line:

```bash
HwFramework-IPSA/build/bin/ctrl_init_dataplane \
  HwFramework-IPSA/build/model_dataplane.json quantized_vectors.txt
```
