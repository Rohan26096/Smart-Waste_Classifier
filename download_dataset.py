from pathlib import Path
import urllib.request
import zipfile
import tempfile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "raw"

URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

def main():
    DEST.mkdir(parents=True, exist_ok=True)

    print("Downloading actual TrashNet dataset...")

    request = urllib.request.Request(
        URL, headers={"User-Agent": "Smart-Waste-Classifier"}
    )

    with tempfile.TemporaryDirectory() as temp:
        archive_path = Path(temp) / "trashnet.zip"

        with urllib.request.urlopen(request, timeout=180) as response:
            archive_path.write_bytes(response.read())

        print("Download complete. Extracting images...")

        with zipfile.ZipFile(archive_path) as archive:
            counts = {name: 0 for name in CLASSES}

            for member in archive.infolist():
                if member.is_dir():
                    continue

                parts = Path(member.filename).parts

                for index, part in enumerate(parts[:-1]):
                    if part in CLASSES and parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
                        target = DEST / part / parts[-1]
                        target.parent.mkdir(parents=True, exist_ok=True)

                        with archive.open(member) as src, target.open("wb") as dst:
                            dst.write(src.read())

                        counts[part] += 1
                        break

        print("\nDataset download summary:")
        for name, count in counts.items():
            print(f"{name}: {count}")

        total = sum(counts.values())
        print(f"\nTotal images: {total}")

        if total != 2527 or any(counts[c] == 0 for c in CLASSES):
            raise RuntimeError("Dataset extraction incomplete. Check the archive.")

        print("\nTrashNet dataset successfully installed!")

if __name__ == "__main__":
    main()
