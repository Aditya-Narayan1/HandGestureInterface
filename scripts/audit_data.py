"""Inspect local gesture archives without extracting or copying their contents."""
import json
import os
import zipfile
from collections import Counter

SOURCES = [
    (r"D:\Gesture Recog Dataset.zip", "video"),
    (r"D:\Hand Gesture Dataset Numero.zip", "image"),
    (r"D:\Hand Gesture Recognition Dataset.zip", "image"),
]

def main():
    total = 0
    report = []
    for path, kind in SOURCES:
        if not os.path.isfile(path):
            report.append({"path": path, "status": "not found"})
            continue
        with zipfile.ZipFile(path) as archive:
            files = [x for x in archive.infolist() if not x.is_dir()]
            expanded = sum(x.file_size for x in files)
            total += expanded
            labels, subjects = Counter(), set()
            for item in files:
                parts = item.filename.replace("\\", "/").split("/")
                if kind == "video" and len(parts) >= 3 and parts[0] == "files":
                    subjects.add(parts[1]); labels[os.path.splitext(parts[-1])[0]] += 1
                elif kind == "image" and len(parts) >= 3:
                    labels[parts[-2]] += 1
            report.append({"path": path, "archive_mb": round(os.path.getsize(path)/1e6, 1),
                           "expanded_mb": round(expanded/1e6, 1), "files": len(files),
                           "kind": kind, "subjects_detected": sorted(subjects),
                           "labels_or_folders": dict(labels)})
    result = {"archives": report, "total_expanded_gb": round(total/1e9, 3),
              "cap_gb": 25, "copied_or_extracted": False,
              "warning": "Image archives do not contain verified subject IDs; do not report them as subject-independent."}
    os.makedirs("reports", exist_ok=True)
    with open("reports/data_audit.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
