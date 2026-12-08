"""Run named preparation stages with input and output receipts."""

from datetime import datetime, timezone
import fcntl
from glob import glob
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib


def signature(paths):
    digest = hashlib.sha256()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        contents = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in contents:
            staging = any(part == ".pipeline" or part.startswith(".stage-") for part in item.relative_to(path).parts)
            if not staging and item.is_file():
                stat = item.stat()
                digest.update(f"{item}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def publish(receipt, value):
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(receipt)


def input_paths(folder, entries):
    for entry in entries:
        if not any(mark in entry for mark in "*?["):
            yield folder / entry
            continue
        found = [Path(path) for path in sorted(glob(str(folder / entry), recursive=True))]
        if not found:
            raise FileNotFoundError(folder / entry)
        yield from found


PLAN_TASKS = {"maptr-scenes", "tracker-scenes", "regions", "patches", "splits", "initializers",
              "sd-conditions", "verify"}


def _check_readable(path):
    permissions = os.R_OK | (os.X_OK if path.is_dir() else 0)
    if not path.exists():
        raise FileNotFoundError(path)
    if not os.access(path, permissions):
        raise PermissionError(path)


def _validate_plan(config, root, stages):
    if not stages:
        raise ValueError("The preparation plan has no stages")
    stage_ids = [stage["id"] for stage in stages]
    if len(set(stage_ids)) != len(stage_ids) or any(not re.fullmatch(r"[a-z0-9_-]+", name) for name in stage_ids):
        raise ValueError("Each stage needs a unique lowercase ID")
    generated = set()
    for stage in stages:
        name = stage["id"]
        task = stage["task"]
        if task not in PLAN_TASKS:
            raise ValueError(f"{name}: unsupported preparation task {task!r}")
        if any(arg == "--data-root" or arg.startswith("--data-root=") for arg in stage.get("args", [])):
            raise ValueError(f"{name}: the derived output root is controlled by the plan")
        try:
            for path in input_paths(config.parent, stage["inputs"]):
                _check_readable(path)
            for entry in stage.get("data_inputs", []):
                path = (root / entry).resolve()
                if not any(path.is_relative_to(parent) for parent in generated):
                    for existing in input_paths(root, [entry]):
                        _check_readable(existing)
        except (FileNotFoundError, PermissionError) as exc:
            raise ValueError(f"{name}: missing or unreadable input: {exc}") from exc
        outputs = [(root / entry).resolve() for entry in stage["outputs"]]
        if not outputs:
            raise ValueError(f"{name}: the stage has no output check")
        for path in outputs:
            if path == root or not path.is_relative_to(root):
                raise ValueError(f"{name}: plan output must be under the canonical data root")
            if path in generated:
                raise ValueError(f"{name}: multiple stages claim {path}")
            generated.add(path)


def run_plan(config, data_root, run_stage, *, check_only=False):
    root = Path(data_root).resolve()
    config = Path(config).resolve()
    with config.open("rb") as stream:
        stages = tomllib.load(stream).get("stage", [])
    _validate_plan(config, root, stages)
    if check_only:
        print(f"Checked inputs and dependencies for {len(stages)} preparation stages", flush=True)
        return

    folder = root / ".pipeline"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in stages:
            task = stage["task"]
            args = stage.get("args", [])
            inputs = [*input_paths(config.parent, stage["inputs"]),
                      *input_paths(root, stage.get("data_inputs", []))]
            outputs = [root / p for p in stage["outputs"]]
            key = {"task": task, "args": args, "inputs": signature(inputs)}
            receipt = folder / (stage["id"] + ".json")
            if receipt.exists():
                previous = json.loads(receipt.read_text())
                if previous["source"] != key:
                    raise ValueError(f"Inputs changed for {stage['id']}; choose a new data version")
                try:
                    if previous.get("state") == "complete" and previous["outputs"] == signature(outputs):
                        print(f"{stage['id']}: verified outputs already present", flush=True)
                        continue
                except FileNotFoundError:
                    pass
            print(f"{stage['id']}: running {task}", flush=True)
            publish(receipt, {"state": "running", "source": key})
            previous_cwd = Path.cwd()
            try:
                os.chdir(config.parent)
                outcome = run_stage([task, "--data-root", str(root), *args])
            finally:
                os.chdir(previous_cwd)
            if outcome not in (None, 0):
                raise RuntimeError(f"Stage {stage['id']} returned {outcome}")
            if signature(inputs) != key["inputs"]:
                raise RuntimeError(f"Inputs changed while running {stage['id']}")
            publish(receipt, {"state": "complete", "source": key, "outputs": signature(outputs),
                              "finished_at": datetime.now(timezone.utc).isoformat()})
