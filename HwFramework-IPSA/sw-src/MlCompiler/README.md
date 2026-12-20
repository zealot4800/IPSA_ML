# MlCompiler

`ml_compiler` consumes one selected `SwFramework` package directory. The package must contain `graph.json` and `params.npz` in software graph schema `3.0.0`. It reads feature order, dimensions, power-of-two weight codes, integer biases, scales, widths, rounding/saturation, and classification semantics without changing them.

The [behavioral target](../../target.json) defines the available processor stages, parameter storage, and metadata capacity. FPGA timing and throughput depend on the synthesized kernel.

The compiler chooses one fixed NPB shape and stage placement for the entire model. It partitions each layer's weight matrix into rectangular slices by dividing its features and output neurons into contiguous groups. Group sizes along each dimension differ by at most one. Every active ML stage gets one block with the same feature and neuron dimensions. A smaller slice fills the leading rows and columns of its block, with zeros in the remaining weights, biases and feature lanes. Valid lane counts and offsets determine which values enter or leave packet metadata.

The search fills as many ML slots as possible within the processor, padded parameter and metadata limits. It then minimizes the busiest stage's estimated work, the fixed block area, scratch use and the sum of squared useful work, in that order. For a fixed shape of `F` features by `N` neurons, the work estimate charges `F × N` weight slots at every stage, plus `N` units for each applicable operation: reading partial sums, completing neurons and comparing class scores. The estimate describes compiler placement. FPGA stage timing depends on synthesis.

Feature tiles accumulate into signed 64-bit per-vector scratch. Each real neuron receives its bias, saturation, and activation after its last feature tile. The final layer considers only valid class logits, carrying the highest logit and its class index across output tiles. The compiler accounts for scratch alongside packet metadata in the target budget. The `placement` section of `metadata_context.json` records the fixed dimensions, valid slice offsets and counts, padded weight slots, per-stage work estimate, and scratch cost. Remove the obsolete `placement_policy` field when updating a custom target file.

```bash
cmake -S HwFramework-IPSA -B HwFramework-IPSA/build/joint-tiling
cmake --build HwFramework-IPSA/build/joint-tiling --target ml_compiler dataplane_server ctrl_init_dataplane -j

HwFramework-IPSA/build/joint-tiling/bin/ml_compiler \
  SwFramework/outputs/<dataset>/<run-id> \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/target.json
```

The output remains controller-compatible: `metadata_context.json` contains model I/O metadata and neuron contexts, while `processor.json` contains only active model processors. Merge these over an existing forwarding configuration, leaving unused/reserved processors intact:

```bash
python3 HwFramework-IPSA/scripts/merge_neuron_tables.py \
  --base "$PWD/HwFramework-IPSA/build/classifier_ipbm.json" \
  --overlay "$PWD/HwFramework-IPSA/build/model-overlay/metadata_context.json" \
  --overlay "$PWD/HwFramework-IPSA/build/model-overlay/processor.json" \
  --output "$PWD/HwFramework-IPSA/build/model_dataplane.json"
```

Stop inference traffic before loading the complete merged configuration, then use the existing controller:

```bash
HwFramework-IPSA/build/joint-tiling/bin/ctrl_init_dataplane HwFramework-IPSA/build/model_dataplane.json
```

Inputs are preprocessed signed 16-bit integers in the exact `model_io.input.feature_order` order, packed most-significant bit first into the configured input metadata header. The final metadata header contains one unsigned 16-bit class index. The label is defined by `model_io.prediction.class_mapping`. Rebuild the controller and CPU dataplane together so both support the tiled context fields.

For ordinary evaluation with real quantized vectors, put one comma- or whitespace-separated vector per line and pass it while loading. The controller sends each vector through the configured IPSA `Pipeline` and prints one class index per line:

```bash
HwFramework-IPSA/build/joint-tiling/bin/ctrl_init_dataplane \
  HwFramework-IPSA/build/model_dataplane.json quantized_vectors.txt
```
