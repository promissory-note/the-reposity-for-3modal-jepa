from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER = PROJECT_ROOT / "data/manifest/dataset_candidates.json"
CSV_PATH = PROJECT_ROOT / "DATASET_CATALOG.csv"
JSONL_PATH = PROJECT_ROOT / "DATASET_CATALOG.jsonl"

REQUIRED = {
    "dataset_id", "official_name", "aliases", "parent_dataset",
    "related_datasets", "research_domain", "task_types", "official_project_url",
    "official_paper_url", "official_repository_url", "official_download_url",
    "dataset_card_url", "date_checked", "has_video", "has_raw_audio",
    "has_speech", "has_narration_audio", "has_transcript",
    "has_audio_event_caption", "has_visual_caption", "has_dialogue", "has_qa",
    "has_action_label", "synchronization_type", "timestamp_precision",
    "raw_media_available", "only_urls_or_ids", "only_precomputed_features",
    "access_type", "video_license", "original_audio_license",
    "narration_audio_license", "transcript_license", "annotation_license",
    "metadata_license", "code_license", "training_use_status",
    "training_role", "technical_fit_score", "legal_access_readiness",
    "overall_priority", "tier",
}


def _load():
    return json.loads(MASTER.read_text(encoding="utf-8"))


def test_catalog_counts_and_required_fields():
    data = _load()
    summary = data["summary"]
    records = data["candidates"]
    assert 70 <= len(records) <= 120
    assert summary["candidate_count"] == len(records)
    assert len({record["dataset_id"] for record in records}) == len(records)
    assert summary["official_link_count"] >= 45
    assert summary["deep_review_count"] >= 25
    assert set(summary["family_counts"]) == {"A", "B", "C", "D", "E", "F"}
    for record in records:
        assert REQUIRED <= set(record), record["dataset_id"]
        assert record["tier"] in {1, 2, 3, 4}
        assert record["training_use_status"] in {
            "clearly_permitted",
            "permitted_with_conditions",
            "permission_or_account_required",
            "unclear",
            "not_permitted",
            "not_applicable",
            "not_yet_checked",
        }
        assert record["overall_priority"] == (
            record["technical_fit_score"] + record["legal_access_readiness"]
        )


def test_csv_jsonl_and_master_are_consistent():
    master = _load()["candidates"]
    jsonl = [
        json.loads(line)
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(master) == len(jsonl) == len(rows)
    master_ids = [record["dataset_id"] for record in master]
    assert [record["dataset_id"] for record in jsonl] == master_ids
    assert [row["dataset_id"] for row in rows] == master_ids


def test_only_clear_usability_flag_is_set():
    records = _load()["candidates"]
    usable = [record for record in records if record["usable_now"]]
    assert len(usable) == 1
    assert usable[0]["dataset_id"] == "perception_test"
    assert usable[0]["training_use_status"] == "clearly_permitted"
    assert all(
        record["training_use_status"] != "clearly_permitted"
        for record in records
        if record["dataset_id"] != "perception_test"
    )
