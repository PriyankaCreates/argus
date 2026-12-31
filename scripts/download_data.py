"""Download ESA-ADB Mission 1 (3.8 GB) from Zenodo and unpack it.

Some files in the archive use Deflate64, which Python's zipfile cannot read,
so this calls the system `unzip`.

usage: python scripts/download_data.py <data folder>
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/15237121/files/ESA-Mission1.zip/content"


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = folder / "ESA-Mission1.zip"
    if not zip_path.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, zip_path)
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(folder)], check=True)
    print("unpacked to", folder / "ESA-Mission1")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
