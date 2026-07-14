from __future__ import annotations

import copy
import json
import pathlib
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BASIC_PATH = REPO_ROOT / "rP4-compiler" / "rp4c" / "basic.json"
METADATA_PATH = REPO_ROOT / "sw-src" / "tables" / "metadata_context.json"
SIGMOID_PATH = REPO_ROOT / "sw-src" / "tables" / "sigmoid_table.json"
EXP_PATH = REPO_ROOT / "sw-src" / "tables" / "exp_table.json"
PROCESSOR_PATH = REPO_ROOT / "sw-src" / "tables" / "processor.json"
OUTPUT_PATH = REPO_ROOT / "build" / "combined_router_neuron.json"

NEURON_STAGE_OFFSET = 1
NEURON_HEADER_REMAP = {
    30: 26,
    31: 27,
}
NEURON_METADATA_ORDER = [26, 27, 29, 28]
ROUTER_FEATURE_COPY_BITS = 64
DATAPLANE_METADATA_BYTES = 512


def load_json(path: pathlib.Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def remap_header_ids(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in {"id", "header_id"} and isinstance(item, int):
                out[key] = NEURON_HEADER_REMAP.get(item, item)
            else:
                out[key] = remap_header_ids(item)
        return out
    if isinstance(value, list):
        return [remap_header_ids(item) for item in value]
    return value


def route_to_neuron_chain(router_proc: dict[str, Any]) -> None:
    for matcher in router_proc["matcher"]:
        if matcher["id"] != 0:
            continue
        for action_proc in matcher["action_to_proc"]:
            if action_proc["action_id"] == 2:
                action_proc["proc_id"] = NEURON_STAGE_OFFSET

    route_action = next(action for action in router_proc["executor"] if action["id"] == 2)
    route_action["primitives"].extend([
        {
            "lvalue": {
                "field_internal_offset": 0,
                "field_length": 16,
                "header_id": 26,
                "type": "FIELD",
            },
            "rvalue": {
                "type": "FIELD",
                "value": {
                    "field_internal_offset": 96,
                    "field_length": 16,
                    "header_id": 2,
                    "type": "FIELD",
                },
            },
        },
        {
            "lvalue": {
                "field_internal_offset": 16,
                "field_length": 16,
                "header_id": 26,
                "type": "FIELD",
            },
            "rvalue": {
                "type": "FIELD",
                "value": {
                    "field_internal_offset": 112,
                    "field_length": 16,
                    "header_id": 2,
                    "type": "FIELD",
                },
            },
        },
        {
            "lvalue": {
                "field_internal_offset": 32,
                "field_length": 16,
                "header_id": 26,
                "type": "FIELD",
            },
            "rvalue": {
                "type": "FIELD",
                "value": {
                    "field_internal_offset": 128,
                    "field_length": 16,
                    "header_id": 2,
                    "type": "FIELD",
                },
            },
        },
        {
            "lvalue": {
                "field_internal_offset": 48,
                "field_length": 16,
                "header_id": 26,
                "type": "FIELD",
            },
            "rvalue": {
                "type": "FIELD",
                "value": {
                    "field_internal_offset": 144,
                    "field_length": 16,
                    "header_id": 2,
                    "type": "FIELD",
                },
            },
        },
    ])


def make_neuron_gateway() -> dict[str, Any]:
    return {
        "expressions": [],
        "next_table": {
            "default": {
                "type": "TABLE",
                "value": 0,
            },
            "entries": [],
        },
    }


def shift_neuron_processor(proc: dict[str, Any], old_id: int) -> dict[str, Any]:
    shifted = remap_header_ids(copy.deepcopy(proc))
    new_id = old_id + NEURON_STAGE_OFFSET
    shifted["id"] = new_id
    shifted["gateway"] = make_neuron_gateway()

    for matcher in shifted.get("matcher", []):
        matcher["action_to_proc"] = [
            {
                "action_id": 0,
                "proc_id": (
                    proc.get("next_proc", -1) + NEURON_STAGE_OFFSET
                    if proc.get("next_proc", -1) >= 0
                    else -1
                ),
            }
        ]

    shifted.pop("next_proc", None)
    return shifted


def assign_neuron_metadata_offsets(combined_metadata: list[dict[str, Any]],
                                   neuron_metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metadata_by_id = {item["id"]: item for item in combined_metadata}
    neuron_by_id = {item["id"]: item for item in neuron_metadata}
    next_offset = max(item["offset"] + item["length"] for item in combined_metadata)

    for header_id in NEURON_METADATA_ORDER:
        item = neuron_by_id.get(header_id)
        if item is None:
            continue
        item["offset"] = next_offset
        metadata_by_id[header_id] = item
        next_offset += item["length"]

    if next_offset > DATAPLANE_METADATA_BYTES:
        raise ValueError(
            "combined metadata requires "
            f"{next_offset} bytes, but dataplane META_LEN is "
            f"{DATAPLANE_METADATA_BYTES} bytes"
        )

    return list(metadata_by_id.values())


def warn_if_router_features_are_insufficient(metadata_overlay: dict[str, Any]) -> None:
    input_header = next(
        item for item in metadata_overlay["metadata"]
        if item["id"] == NEURON_HEADER_REMAP[30]
    )
    required_bits = input_header["length"] * 8
    if required_bits > ROUTER_FEATURE_COPY_BITS:
        required_features = required_bits // 16
        copied_features = ROUTER_FEATURE_COPY_BITS // 16
        print(
            "WARNING: combined router wrapper only copies "
            f"{copied_features} 16-bit feature words, but the ML model expects "
            f"{required_features}. The neuron stages will load, but inference "
            "will not match the trained software model until the packet feature "
            "ingress path is extended or the model is retrained for fewer features."
        )


def main() -> None:
    combined = load_json(BASIC_PATH)
    metadata_overlay = remap_header_ids(load_json(METADATA_PATH))
    sigmoid_overlay = load_json(SIGMOID_PATH)
    exp_overlay = load_json(EXP_PATH)
    processor_overlay = load_json(PROCESSOR_PATH)

    route_to_neuron_chain(combined["processor_0"])
    warn_if_router_features_are_insufficient(metadata_overlay)

    combined["metadata"] = assign_neuron_metadata_offsets(
        combined["metadata"],
        metadata_overlay["metadata"],
    )

    combined["model_name"] = metadata_overlay.get("model_name", "combined_router_neuron")
    combined["neuron_primitive_contexts"] = metadata_overlay["neuron_primitive_contexts"]
    combined["sigmoid_table"] = sigmoid_overlay["sigmoid_table"]
    combined["exp_table"] = exp_overlay["exp_table"]

    for idx in range(12):
        key = f"processor_{idx}"
        combined[f"processor_{idx + NEURON_STAGE_OFFSET}"] = shift_neuron_processor(
            processor_overlay[key],
            idx,
        )

    for idx in range(13, 16):
        combined.pop(f"processor_{idx}", None)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
        handle.write("\n")

    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("Router processor: 0")
    print("Neuron processors: 1..12")


if __name__ == "__main__":
    main()
