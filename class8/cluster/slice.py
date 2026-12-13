from __future__ import annotations

import argparse
import subprocess
import sys

PLACEHOLDER = 'nvidia.com/gpumem: "16384"'


def slice_mib(mem_mib: int, gpu_count: int) -> tuple[int, int] | None:
    if gpu_count >= 2:
        size = mem_mib // 2 + 2048
        return (size, size)
    if mem_mib > 50_000:
        return (22528, 27648)
    return None


def render(manifest: str, mem_mib: int, gpu_count: int) -> str:
    pair = slice_mib(mem_mib, gpu_count)
    if pair is None:
        return manifest
    first, second = pair
    if first == second:
        return manifest.replace(PLACEHOLDER, f'nvidia.com/gpumem: "{first}"')
    rendered = manifest.replace(PLACEHOLDER, f'nvidia.com/gpumem: "{first}"', 1)
    return rendered.replace(PLACEHOLDER, f'nvidia.com/gpumem: "{second}"', 1)


def probe_gpus() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"nvidia-smi failed: {exc}") from exc
    rows = [line.strip() for line in out.splitlines() if line.strip()]
    if not rows:
        raise SystemExit("nvidia-smi returned no GPUs")
    mem = int(rows[0].split()[0])
    return mem, len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the HAMi manifest with GPU slices filled in.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mem-mib", type=int)
    parser.add_argument("--gpus", type=int)
    args = parser.parse_args(argv)
    if (args.mem_mib is None) ^ (args.gpus is None):
        parser.error("pass --mem-mib and --gpus together, or neither to read nvidia-smi")
    if args.mem_mib is None:
        mem, gpus = probe_gpus()
    else:
        mem, gpus = args.mem_mib, args.gpus
    text = open(args.manifest, encoding="utf-8").read()
    sys.stdout.write(render(text, mem, gpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
