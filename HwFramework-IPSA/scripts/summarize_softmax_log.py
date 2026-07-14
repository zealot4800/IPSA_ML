from __future__ import annotations

import argparse
import json
import pathlib
import re


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_LOG = REPO_ROOT / "build" / "combined_router_neuron.log"
DEFAULT_COMBINED = REPO_ROOT / "build" / "combined_router_neuron.json"

SOFTMAX_PATTERN = re.compile(r"softmax ctx (?P<context>\d+) approx_probabilities: (?P<values>.*)$")


def load_json(path: pathlib.Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_manifest(path: pathlib.Path | None) -> pathlib.Path | None:
    if path is not None:
        return path
    if not DEFAULT_COMBINED.exists():
        return None
    model_name = load_json(DEFAULT_COMBINED).get("model_name")
    if not model_name:
        return None
    candidate = WORKSPACE_ROOT / "SwFramework" / "saved_models" / "manifests" / f"{model_name}_manifest.json"
    return candidate if candidate.exists() else None


def class_names_from_manifest(path: pathlib.Path | None) -> list[str]:
    if path is None:
        return []
    manifest = load_json(path)
    return manifest.get("dataset", {}).get("class_names", [])


def parse_probabilities(line: str) -> tuple[int, list[float]] | None:
    match = SOFTMAX_PATTERN.search(line)
    if not match:
        return None
    values = [float(value) for value in match.group("values").split()]
    return int(match.group("context")), values


def summarize(log_path: pathlib.Path, class_names: list[str]) -> None:
    count = 0
    with log_path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.decode("utf-8", errors="ignore")
            parsed = parse_probabilities(line)
            if parsed is None:
                continue
            count += 1
            context_id, probabilities = parsed
            best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
            best_name = (
                class_names[best_index]
                if best_index < len(class_names)
                else f"class_{best_index}"
            )
            top = sorted(
                enumerate(probabilities),
                key=lambda item: item[1],
                reverse=True,
            )[:3]
            top_text = ", ".join(
                f"{class_names[idx] if idx < len(class_names) else f'class_{idx}'}={prob:.6g}"
                for idx, prob in top
            )
            print(
                f"#{count} ctx={context_id} predicted={best_name} "
                f"confidence={probabilities[best_index]:.6g} top3=[{top_text}]"
            )
    if count == 0:
        raise SystemExit(f"No softmax probability lines found in {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize dataplane softmax log lines.")
    parser.add_argument("--log", type=pathlib.Path, default=DEFAULT_LOG)
    parser.add_argument("--manifest", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = resolve_manifest(args.manifest)
    class_names = class_names_from_manifest(manifest_path)
    if manifest_path is not None:
        print(f"Manifest: {manifest_path}")
    summarize(args.log, class_names)


if __name__ == "__main__":
    main()
