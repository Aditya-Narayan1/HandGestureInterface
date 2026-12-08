"""Extract the supplied capped image archive into data/public (36 MB expanded)."""
import os, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ARCHIVE = r"D:\Hand Gesture Recognition Dataset.zip"
DEST = os.path.join(ROOT, "data", "public")
MAX_BYTES = 25 * 1024**3

def main():
    if not os.path.isfile(ARCHIVE):
        raise SystemExit("Dataset archive not found: {}".format(ARCHIVE))
    os.makedirs(DEST, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as zf:
        entries = [i for i in zf.infolist() if not i.is_dir()]
        total = sum(i.file_size for i in entries)
        if total > MAX_BYTES:
            raise SystemExit("Archive exceeds configured 25 GB data cap")
        root = os.path.abspath(DEST) + os.sep
        for item in entries:
            target = os.path.abspath(os.path.join(DEST, item.filename.replace("/", os.sep)))
            if not target.startswith(root):
                raise SystemExit("Unsafe archive path: {}".format(item.filename))
        zf.extractall(DEST)
    print("Extracted {:,} MB into {}".format(round(total/1024**2), DEST))

if __name__ == "__main__": main()
