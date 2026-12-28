#!/usr/bin/env python3
"""Run Cargo integration tests in disk-bounded batches, pruning finished test binaries.

A crate with hundreds of integration test targets (such as `tonalang`, with 370+
files under `tests/`) can produce 50+ GiB of linked test executables under
`target/debug/deps/`, exhausting GitHub Actions runner disks. Running in fixed
batches and removing only each completed batch's test executables keeps shared
`.rlib` dependency artifacts warm while keeping peak disk usage flat.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

KEEP_SUFFIXES = frozenset({".rlib", ".rmeta", ".so", ".dylib", ".dll", ".a", ".lib"})


def discover_integration_tests(package: str) -> list[str]:
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(proc.stdout)
    for pkg in meta.get("packages", []):
        if pkg.get("name") == package:
            names = [
                t["name"]
                for t in pkg.get("targets", [])
                if "test" in t.get("kind", [])
            ]
            return sorted(set(names))
    raise RuntimeError(f"Package {package!r} not found in cargo metadata")


def prune_test_binaries(
    target_dir: Path, package: str, target_names: list[str]
) -> tuple[int, int]:
    """Remove compiled integration test executables across both legacy Cargo (`deps/`)
    and Cargo 1.100+ (`build/<package>/<hash>/out/`) artifact layouts."""
    prefixes = tuple(f"{name.replace('-', '_')}-" for name in target_names)
    candidate_dirs: list[Path] = []
    deps_dir = target_dir / "debug" / "deps"
    if deps_dir.is_dir():
        candidate_dirs.append(deps_dir)
    pkg_build_dir = target_dir / "debug" / "build" / package
    if pkg_build_dir.is_dir():
        for hash_dir in pkg_build_dir.iterdir():
            out_dir = hash_dir / "out"
            if out_dir.is_dir():
                candidate_dirs.append(out_dir)

    removed_files = 0
    reclaimed_bytes = 0
    for directory in candidate_dirs:
        for entry in directory.iterdir():
            if not entry.is_file():
                continue
            if entry.suffix in KEEP_SUFFIXES:
                continue
            if not entry.name.startswith(prefixes):
                continue
            size = entry.stat().st_size
            entry.unlink()
            removed_files += 1
            reclaimed_bytes += size
    return (removed_files, reclaimed_bytes)


def free_disk_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024.0 ** 3)


def run_batches(
    package: str,
    batch_size: int,
    jobs: int,
    test_threads: int,
    exclude: set[str],
    dry_run: bool,
) -> int:
    tests = [t for t in discover_integration_tests(package) if t not in exclude]
    if not tests:
        print(f"No integration test targets found for package {package!r}")
        return 0

    total_batches = (len(tests) + batch_size - 1) // batch_size
    target_dir = Path("target")
    print(
        f"Running {len(tests)} integration test targets for {package} in "
        f"{total_batches} batches of up to {batch_size} "
        f"(free disk: {free_disk_gib(Path('.')):.1f} GiB)",
        flush=True,
    )

    for idx in range(0, len(tests), batch_size):
        batch_num = (idx // batch_size) + 1
        batch = tests[idx : idx + batch_size]
        cmd = ["cargo", "test", "-j", str(jobs), "-p", package]
        for target in batch:
            cmd.extend(["--test", target])
        cmd.extend(["--", f"--test-threads={test_threads}"])

        print(
            f"\n=== Batch {batch_num}/{total_batches} ({len(batch)} targets: "
            f"{batch[0]} .. {batch[-1]}) ===",
            flush=True,
        )
        if dry_run:
            print("DRY RUN:", " ".join(cmd), flush=True)
            continue

        subprocess.run(cmd, check=True)
        removed, reclaimed = prune_test_binaries(target_dir, package, batch)
        print(
            f"Batch {batch_num}/{total_batches} passed; pruned {removed} files "
            f"({reclaimed / (1024.0 ** 2):.1f} MiB), free disk: "
            f"{free_disk_gib(Path('.')):.1f} GiB",
            flush=True,
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="tonalang", help="Cargo package name")
    parser.add_argument("--batch-size", type=int, default=25, help="Targets per batch")
    parser.add_argument("--jobs", type=int, default=4, help="Cargo build jobs (-j)")
    parser.add_argument(
        "--test-threads", type=int, default=2, help="libtest --test-threads"
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Integration test target name to skip (repeatable)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running"
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    return run_batches(
        package=args.package,
        batch_size=args.batch_size,
        jobs=args.jobs,
        test_threads=args.test_threads,
        exclude=set(args.exclude),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
