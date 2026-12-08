import json

import numpy as np
import pytest

from csmapping.crowdsourced import initializer
from csmapping.storage import CanonicalDataset, CanonicalWriter


def test_initializer_reuses_verified_regions_after_interruption(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    writer = CanonicalWriter(prepared)
    writer.write_scenes("nuscenes", "maptrv2", [("scene-test", {"trajectory": [np.eye(4)]})])
    for region_id in ("000", "001"):
        writer.write_region(region_id, {"scene_names": ["scene-test"]})
    dataset = CanonicalDataset(prepared)
    output = CanonicalWriter(tmp_path / "output")
    completed_regions = []
    fail = True
    element = {"cls_name": "divider", "type": "vectorized", "geom": np.array([[0.0, 0.0], [1.0, 0.0]])}

    def fit(store, region_id, source_ids):
        assert store.root == prepared and source_ids == ["scene-test"]
        if region_id == "001" and fail:
            raise RuntimeError("simulate interruption")
        completed_regions.append(region_id)
        return [element]

    monkeypatch.setattr(initializer, "_fit_source_scenes", fit)
    with pytest.raises(RuntimeError, match="simulate interruption"):
        initializer.write_initializers(dataset, output, source="recomputed")
    assert completed_regions == ["000"]

    fail = False
    collection = initializer.write_initializers(dataset, output, source="recomputed")
    assert completed_regions == ["000", "001"]
    manifest = json.loads((collection / "manifest.json").read_text())
    assert manifest["ids"] == ["000", "001"] and manifest["source_signature"]
    assert initializer.write_initializers(dataset, output, source="recomputed") == collection
    assert completed_regions == ["000", "001"]

    record = collection / "records.parquet"
    record.write_bytes(record.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="Hash mismatch"):
        initializer.write_initializers(dataset, output, source="recomputed")
