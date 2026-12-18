#!/usr/bin/env python3
"""Fetch public trace metadata, recording source and local checksums."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

SOURCES = {
    "mooncake": {
        "url": "https://raw.githubusercontent.com/kvcache-ai/Mooncake/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/FAST25-release/traces/toolagent_trace.jsonl",
        "filename": "mooncake-toolagent.jsonl", "format": "jsonl",
        "description": "Mooncake FAST25 tool/agent metadata; timestamps in milliseconds; 512-token prefix blocks",
    },
    "copilot": {
        "url": "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/date.2026-06-06.tar.gz",
        "filename": "copilot-2026-06-06.tar.gz", "format": "tar.gz",
        "description": "June 6 metadata partition; a bounded pilot sample, not the full seven-day population",
    },
    "tracelab": {
        "url": "https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz",
        "filename": "tracelab-v0.0.1.jsonl.gz", "format": "jsonl.gz",
        "sha256": "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b",
        "description": "TraceLab sanitized metadata release v0.0.1, CC BY 4.0",
    },
    "azure": {
        "url": "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv",
        "filename": "azure-code-head.csv", "format": "csv",
        "description": "Initial bounded rows of Azure code lengths/timestamps; CC BY attribution",
    },
}


def fetch(name, destination, rows):
    source = SOURCES[name]
    target = destination / source["filename"]
    destination.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    partial = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(source["url"], timeout=60) as response, partial.open("wb") as stream:
        if name == "azure":
            for _ in range(rows + 1):
                line = response.readline()
                if not line:
                    break
                stream.write(line)
        else:
            while block := response.read(1024 * 1024):
                stream.write(block)
    digest = hashlib.file_digest(partial.open("rb"), "sha256").hexdigest()
    if source.get("sha256") and digest != source["sha256"]:
        raise ValueError(f"published checksum mismatch for {name}")
    partial.replace(target)
    normalized_input = target
    if name == "copilot":
        # Read regular members without extracting arbitrary paths from the archive.
        normalized_input = destination / "copilot-session-sample.jsonl"
        count = 0
        with tarfile.open(target, "r:gz") as archive, normalized_input.open("wb") as out:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".jsonl.gz"):
                    continue
                with gzip.GzipFile(fileobj=archive.extractfile(member)) as shard:
                    for line in shard:
                        if line.strip():
                            json.loads(line)
                            out.write(line)
                            count += 1
                        if count >= rows:
                            break
                if count >= rows:
                    break
        if not count:
            raise ValueError("archive has no JSONL session records")
    manifest = {**source, "download_sha256": digest, "bytes": target.stat().st_size,
                "sample_input": str(normalized_input), "row_limit": rows,
                "sample_sha256": hashlib.file_digest(normalized_input.open("rb"), "sha256").hexdigest()}
    target.with_suffix(target.suffix + ".provenance.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=[*SOURCES, "all"])
    parser.add_argument("--out", type=Path, default=Path("data/downloads"))
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args()
    for source in SOURCES if args.source == "all" else [args.source]:
        print(json.dumps(fetch(source, args.out, args.rows)), flush=True)
