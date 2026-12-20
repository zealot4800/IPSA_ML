# Alveo U55C IPSA streaming dataplane

The U55C kernel combines a 512-bit AXI packet-forwarding stream with integer MLP inference. The XRT host supplies model configuration, signed 16-bit feature vectors, and a result buffer.

The synthesized limits live beside the implementation in `src/model_config.hpp`: 12 contexts, 256 inputs/values, 32 neurons per context, 65,536 one-byte weight codes, 384 signed 64-bit bias containers, and accumulator widths through 63 bits. The kernel validates configuration before inference. Parameters are loaded at kernel start and remain fixed for that run, so inference must be stopped before replacing them.

Every context uses the same model-wide NPB dimensions and fixed strides for its padded weights and biases. The kernel traverses the entire configured block for each context. Valid lane counts control input slices, partial sums, output writes and classification. The kernel validates zero padding and uses the exported power-of-two weights and accumulator scale. It adds bias once before saturation and activation. Requantization uses nearest ties-to-even with signed 16-bit saturation, and multiclass ties retain the lowest index across valid outputs. The current kernel executes contexts sequentially.

## Prepare model configuration

Compile a selected software package, then serialize its tiled overlay:

```bash
HwFramework-IPSA/build/joint-tiling/bin/ml_compiler \
  SwFramework/outputs/<dataset>/<run-id> \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/target.json

python3 HwFramework-IPSA/hw-u55c/scripts/export_stream_mlp_header.py \
  HwFramework-IPSA/build/model-overlay \
  HwFramework-IPSA/hw-u55c/model-config
```

The adapter writes `model_config.bin`, `weight_codes.bin`, and `biases.bin` using the model's exported quantization. Fixed NPB configurations use binary format version 3. Rebuild the host and the FPGA bitstream from the updated source before loading them on a board.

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
