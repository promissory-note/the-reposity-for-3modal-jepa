"""Download a balanced, fixed slice of the public CREMA-D audiovisual corpus."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REV = "1658cd342dff90010aa843eaeebd53610a08b1dc"
BASE = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/"
SENTENCES = {
    "DFA": "Don't forget a jacket",
    "IOM": "I'm on my way to the meeting",
    "MTI": "Maybe tomorrow it will be cold",
    "TAI": "The airplane is almost full",
    "TIE": "That is exactly what happened",
    "WSI": "We'll stop in a couple of minutes",
}


def clips(confirm=False):
    actors = range(1048, 1064) if confirm else range(1010, 1032)
    for speaker in actors:
        for take in ("ANG", "HAP"):
            for label, code in enumerate(SENTENCES):
                yield f"{speaker}_{code}_{take}_XX.flv", speaker, take, label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--download", action="store_true")
    p.add_argument("--checksums", type=Path)
    a = p.parse_args()
    a.dir.mkdir(exist_ok=True, parents=True)
    expected = json.loads(a.checksums.read_text()) if a.checksums else {}

    def one(row):
        name = row[0]
        file = a.dir / name
        if not file.exists() and a.download:
            for retry in range(3):
                try:
                    with urlopen(
                        BASE + REV + "/VideoFlash/" + name, timeout=45
                    ) as handle:
                        data = handle.read(5_000_001)
                    if not data.startswith(b"FLV") or len(data) > 5_000_000:
                        raise ValueError("bad clip")
                    if expected and hashlib.sha256(data).hexdigest() != expected[name]:
                        raise ValueError("hash mismatch")
                    with file.open("xb") as dst:
                        dst.write(data)
                    break
                except OSError as err:
                    if retry == 2:
                        print(name, str(err), flush=True)
                    else:
                        time.sleep(1 + retry)
        if not file.exists():
            return name, None
        value = hashlib.sha256(file.read_bytes()).hexdigest()
        if expected and value != expected[name]:
            raise ValueError("clip mismatch " + name)
        return name, value

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        result = dict(pool.map(one, clips(a.confirm)))
    print(len(result), "files;", sum(not v for v in result.values()), "absent")
    if not all(result.values()):
        raise SystemExit("incomplete corpus")
    (a.dir / ("confirm.json" if a.confirm else "hashes.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
