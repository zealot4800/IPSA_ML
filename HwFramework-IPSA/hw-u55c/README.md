# Alveo U55C IPSA streaming dataplane

This Vitis HLS project preserves the existing 512-bit AXI packet-forwarding stream and adds the Step 1 integer-MLP primitive to the same kernel. The host uses existing XRT memory arguments for configuration, signed 16-bit feature vectors, and indexed class results; it adds no packet feature extraction or new PCIe/Ethernet subsystem.

The synthesized limits live beside the implementation in `src/model_config.hpp`: 12 contexts, 256 inputs/values, 32 neurons per context, 65,536 one-byte weight codes, 384 signed 64-bit bias containers, and accumulator widths through 63 bits. The kernel validates configuration before inference. Parameters are loaded at kernel start and remain fixed for that run, so inference must be stopped before replacing them.

The arithmetic preserves the Step 1 contract: codes `1..11` and `12..22` select positive and negative powers of two, products are left-aligned to the exported accumulator exponent, all input partial sums are combined before adding bias once, accumulator saturation precedes ReLU, requantization uses nearest ties-to-even with signed 16-bit saturation, and multiclass ties retain the lowest index. Computation is sequential across inputs and contexts; no one-vector-per-cycle rate is assumed.

## Prepare model configuration

Compile a selected software package with Step 1, then serialize its existing overlay output:

```bash
HwFramework-IPSA/build/bin/ml_compiler \
  SwFramework/outputs/<dataset>/<run-id> \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/target.json

python3 HwFramework-IPSA/hw-u55c/scripts/export_stream_mlp_header.py \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/hw-u55c/model-config
```

The adapter writes `model_config.bin`, `weight_codes.bin`, and `biases.bin` without requantizing parameters. Unsupported or oversized configurations are rejected.

## Build

Use the existing U55C platform and build flow:

```bash
source <Vitis-install>/settings64.sh
source /opt/xilinx/xrt/setup.sh
make -C HwFramework-IPSA/hw-u55c TARGET=hw_emu stream_system stream_host
```

For synthesis and implementation on the actual platform, use `TARGET=hw`. Inspect the native Vitis compile/link reports before claiming timing closure.

## Run inference

The vector file contains one comma- or whitespace-separated signed 16-bit vector per line, in `metadata_context.json`'s `model_io.input.feature_order`. Results retain line order:

```bash
HwFramework-IPSA/hw-u55c/build/hw/stream_host \
  HwFramework-IPSA/hw-u55c/build/hw/stream_system.xclbin \
  --model-dir HwFramework-IPSA/hw-u55c/model-config \
  --vectors quantized_vectors.txt \
  --device 0
```

To exercise forwarding in the same invocation, add `--packet packet.bin --packet-out forwarded.bin`. The host does not generate substitute packets or feature vectors.
