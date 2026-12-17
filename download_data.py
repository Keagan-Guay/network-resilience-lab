"""Download the public GeoNames city file (no account, no API key) and record its hash.

Source : https://download.geonames.org/export/dump/cities15000.zip
Licence: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/)
         Attribution: GeoNames, https://www.geonames.org
The raw file is NOT stored in the repository (see .gitignore); run this script to fetch it.
"""
from pathlib import Path
import hashlib, json, urllib.request, zipfile, io, sys

ROOT = Path(__file__).resolve().parent
URL = "https://download.geonames.org/export/dump/cities15000.zip"
RAW = ROOT / "data" / "raw"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "network-resilience-lab/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        txt = z.read("cities15000.txt")
    (RAW / "cities15000.txt").write_bytes(txt)
    from netlab.data import txt_to_csv
    txt_to_csv(RAW / "cities15000.txt", RAW / "cities15000.csv")
    rec = {"url": URL, "licence": "CC BY 4.0 (GeoNames)", "zip_sha256": sha256(blob),
           "file": "cities15000.txt", "file_sha256": sha256(txt), "bytes": len(txt)}
    (RAW / "SOURCE.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    print("Note: GeoNames refreshes this file; a different hash later means newer data,"
          " so results may shift slightly. The hash used for published results is in results/manifest.json.")


if __name__ == "__main__":
    sys.exit(main())
