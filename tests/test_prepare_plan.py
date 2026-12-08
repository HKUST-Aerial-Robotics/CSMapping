import json
from pathlib import Path

import pytest

from csmapping.preprocess.plan import run_plan


def test_resume_stage_after_interruption(tmp_path):
    (tmp_path / "input").write_text("same input")
    plan = tmp_path / "plan.toml"
    plan.write_text('[[stage]]\nid="example"\ntask="maptr-scenes"\ninputs=["input"]\noutputs=["part"]\n')
    root = tmp_path / "derived"
    calls = []

    def run(argv):
        calls.append(argv)
        assert Path.cwd() == tmp_path
        if len(calls) == 1:
            raise KeyboardInterrupt
        (root / "part").mkdir()
        (root / "part" / "manifest.json").write_text("published")

    receipt = root / ".pipeline/example.json"
    with pytest.raises(KeyboardInterrupt):
        run_plan(plan, root, run)
    assert json.loads(receipt.read_text())["state"] == "running"
    run_plan(plan, root, run)
    orphan = root / "part" / ".stage-orphaned"
    orphan.mkdir()
    (orphan / "manifest.json").write_text("interrupted before publication")
    run_plan(plan, root, run)
    assert len(calls) == 2
    assert json.loads(receipt.read_text())["state"] == "complete"
    (tmp_path / "input").write_text("new input")
    with pytest.raises(ValueError, match="Inputs changed"):
        run_plan(plan, root, run)



def test_plan_preflight_checks_late_inputs_before_output(tmp_path):
    (tmp_path / "input").touch()
    plan = tmp_path / "plan.toml"
    plan.write_text("""
[[stage]]
id = "first"
task = "maptr-scenes"
inputs = ["input"]
outputs = ["first-output"]

[[stage]]
id = "later"
task = "regions"
inputs = ["required.geojson"]
data_inputs = ["first-output"]
outputs = ["later-output"]
""")
    root = tmp_path / "derived"

    def unexpected(argv):
        pytest.fail(f"Preflight ran a stage: {argv}")

    with pytest.raises(ValueError, match="later:.*required.geojson"):
        run_plan(plan, root, unexpected)
    assert not root.exists()
    (tmp_path / "required.geojson").touch()
    run_plan(plan, root, unexpected, check_only=True)
    assert not root.exists()


def test_prepare_initializer_keeps_source_option(monkeypatch, tmp_path):
    from csmapping.crowdsourced import initializer
    from csmapping.preprocess.cli import main

    def run(args):
        assert args == ["--data-root", str(tmp_path), "--output-root", str(tmp_path),
                        "--source", "recomputed"]

    monkeypatch.setattr(initializer, "main", run)
    main(["initializers", "--data-root", str(tmp_path), "--source", "recomputed"])
