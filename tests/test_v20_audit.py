import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v20_audit as a


def test_time():
    assert a.seconds("00:01:01.5") == 61.5
    assert a.coverage([(2, 6), (3, 5), (5, 7)]) == 5
    d = {"usable": 6, "fold": "fit"}
    first = list(a.windows("P01_01", d, [(1, 4), (2, 5), (4, 5), (5, 6)], 1))[0]
    assert first["past_ids"] == [0] and first["onset_ids"] == [2]


def test_conflict(tmp_path):
    f = tmp_path / "m"
    f.write_text("")
    with pytest.raises(ValueError):
        a.prior(f, {"fit": ["P01"], "guard": ["P01"]})


def test_media(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    v = raw / "P03_001.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=256x144:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=16000",
            "-t",
            "7",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(v),
        ],
        check=True,
    )
    (raw / "P03_002.mp4.part").touch()
    (raw / "P03_003.mp4").write_bytes(b"invalid")
    (raw / "EPIC_100_train.csv").write_text(
        "video_id,start_timestamp,stop_timestamp,narration\nP03_001,0,2,cut\nP03_001,4,5,wash\n"
    )
    (raw / "EPIC_Sounds_train.csv").write_text(
        "video_id,start_timestamp,stop_timestamp,class\nP03_001,2,3,clink\n"
    )
    assert a.inspect(v, 3600, False)[1] == "pending"

    def scan(out):
        subprocess.run(
            [
                sys.executable,
                a.__file__,
                "--root",
                str(raw),
                "--out",
                str(out),
                "--age",
                "0",
                "--verify",
            ],
            check=True,
        )
        return json.loads((out / "summary.json").read_text())["summary"]

    out = tmp_path / "a"
    s = scan(out)
    assert s["old_counts"] == dict(fit=260, search=85, guard=76, validation=80)
    assert s["status"] == dict(ready=1, pending=1, probe_failed_or_incomplete=1)
    assert s["windows"]["1"]["triple"] == 3
    assert s["folds"] == {"fit": 2}
    assert json.loads((out / "windows.jsonl").read_text().splitlines()[0])[
        "past_ids"
    ] == [0, 1]
    with zipfile.ZipFile(out / "metrics.zip") as z:
        assert (
            sorted(z.namelist()) == ["V20_DATA_AUDIT.md", "summary.json"]
            and not z.testzip()
        )
    shutil.copyfile(v, raw / "P07_002.mp4")
    assert scan(tmp_path / "b")["status"]["duplicate_conflict"] == 2
