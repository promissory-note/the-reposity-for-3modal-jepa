from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT_ROOT / "data/manifest/dataset_registry.json"

REQUIRED_FIELDS = {
    "dataset_name",
    "dataset_version",
    "source_id",
    "source_url",
    "official_license_url",
    "original_media_license",
    "original_audio_license",
    "narration_audio_license",
    "annotation_license",
    "transcript_license",
    "access_conditions",
    "redistribution_conditions",
    "commercial_use_conditions",
    "attribution_requirements",
    "license_evidence",
    "training_license_status",
    "review_notes",
}


def test_registry_exists_and_has_required_fields():
    assert REGISTRY.is_file()
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert data["registry_version"] == "1.0"
    assets = data["assets"]
    assert assets
    for asset in assets:
        assert REQUIRED_FIELDS <= set(asset), asset.get("dataset_name")
        assert asset["training_license_status"] in {
            "approved",
            "unreviewed",
            "rejected",
            "permission_required",
        }


def test_no_unreviewed_real_dataset_is_approved():
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    real_assets = [
        asset
        for asset in data["assets"]
        if asset["dataset_name"] != "Synthetic Stage 1 engineering fixture"
    ]
    assert all(
        asset["training_license_status"] != "approved" for asset in real_assets
    )
    assert data["approved_real_data_sources"] == 0
    names = {asset["dataset_name"] for asset in data["assets"]}
    for required in ("QuerYD / QuerYDSegments", "YouCook2", "AVC-1.8M", "MELD"):
        assert required in names
