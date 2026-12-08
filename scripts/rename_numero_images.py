from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path.home() / "Desktop" / "Hand Gesture Dataset Numero"
IMAGE_ROOT = ROOT / "Image"
WORKBOOK = ROOT / "coordinate_dataset_with_filename.xlsx"
MAPPING_CSV = ROOT / "gesture_name_mapping.csv"
BACKUP = ROOT / "coordinate_dataset_with_filename.alphabet_backup.xlsx"

GESTURES = {
    "A": "fist_thumb_side",
    "B": "open_palm",
    "C": "curved_c_hand",
    "D": "index_finger_up",
    "E": "fingers_curled_thumb_over",
    "F": "ok_sign",
    "G": "sideways_point",
    "H": "sideways_two_finger_point",
    "I": "pinky_up",
    "J": "pinky_j_motion",
    "K": "v_sign_thumb_between",
    "L": "l_shape",
    "M": "thumb_under_three_fingers",
    "N": "thumb_under_two_fingers",
    "O": "o_shape",
    "P": "downward_k_shape",
    "Q": "downward_point",
    "R": "crossed_fingers",
    "S": "fist_thumb_over",
    "T": "thumb_between_fingers",
    "U": "two_fingers_together",
    "V": "victory",
    "W": "three_fingers",
    "X": "hooked_index",
    "Y": "shaka",
    "Z": "z_trace_motion",
}


def natural_key(path: Path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def main():
    if not IMAGE_ROOT.is_dir() or not WORKBOOK.is_file():
        raise SystemExit(f"Numero dataset not found at {ROOT}")

    workbook = load_workbook(WORKBOOK)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    filename_col = headers.index("filename") + 1
    label_col = headers.index("label") + 1

    # Use the preserved workbook to keep the CSV mapping reversible on reruns.
    original_name_by_current = {}
    if BACKUP.exists():
        original_sheet = load_workbook(BACKUP, read_only=True, data_only=True).active
        original_headers = [cell.value for cell in original_sheet[1]]
        original_filename_col = original_headers.index("filename")
        original_label_col = original_headers.index("label")
        originals_by_class = {letter: [] for letter in GESTURES}
        for values in original_sheet.iter_rows(min_row=2, values_only=True):
            letter = str(values[original_label_col]).strip().upper()
            if letter in originals_by_class:
                originals_by_class[letter].append(str(values[original_filename_col]).strip())
        for letter, gesture in GESTURES.items():
            current_images = sorted(
                (p for p in (IMAGE_ROOT / letter).glob("*.png") if p.is_file()),
                key=natural_key,
            )
            original_names = sorted(set(originals_by_class[letter]), key=lambda n: natural_key(Path(n)))
            if len(current_images) == len(original_names):
                for current, original in zip(current_images, original_names):
                    original_name_by_current[(letter, current.name)] = original

    # Validate every image and annotation before changing any filenames.
    rename = {}
    for letter, gesture in GESTURES.items():
        folder = IMAGE_ROOT / letter
        images = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
            key=natural_key,
        )
        for index, old_path in enumerate(images, 1):
            new_name = f"{gesture}_{letter}_{index:03d}{old_path.suffix.lower()}"
            new_path = old_path.with_name(new_name)
            if new_path.exists() and new_path != old_path:
                raise SystemExit(f"Target already exists; refusing to overwrite: {new_path}")
            rename[(letter, old_path.name)] = new_name

    rows = []
    seen = set()
    for row in range(2, sheet.max_row + 1):
        letter = str(sheet.cell(row, label_col).value).strip().upper()
        old_name = str(sheet.cell(row, filename_col).value).strip()
        key = (letter, old_name)
        if letter not in GESTURES or key not in rename:
            raise SystemExit(f"Workbook reference has no image/mapping: {key}")
        if key in seen:
            raise SystemExit(f"Duplicate workbook reference: {key}")
        seen.add(key)
        rows.append((row, key, rename[key]))

    if len(seen) != len(rename):
        missing = sorted(set(rename) - seen)
        raise SystemExit(f"Images missing workbook annotations: {missing[:5]} ({len(missing)} total)")

    if not BACKUP.exists():
        shutil.copy2(WORKBOOK, BACKUP)

    renamed = []
    try:
        for (letter, old_name), new_name in rename.items():
            old_path = IMAGE_ROOT / letter / old_name
            new_path = IMAGE_ROOT / letter / new_name
            if old_path != new_path:
                old_path.rename(new_path)
                renamed.append((new_path, old_path))

        for row, _, new_name in rows:
            sheet.cell(row, filename_col).value = new_name
        temp_workbook = WORKBOOK.with_suffix(".renamed.tmp.xlsx")
        workbook.save(temp_workbook)
        temp_workbook.replace(WORKBOOK)
    except Exception:
        for new_path, old_path in reversed(renamed):
            if new_path.exists() and not old_path.exists():
                new_path.rename(old_path)
        raise

    with MAPPING_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["alphabet_class", "gesture_name", "original_filename", "renamed_filename"])
        for (letter, old_name), new_name in rename.items():
            original_name = original_name_by_current.get((letter, old_name), old_name)
            writer.writerow([letter, GESTURES[letter], original_name, new_name])

    print(f"Renamed {len(rename)} images; updated {len(rows)} workbook rows.")
    print(f"Original workbook backup: {BACKUP.name}")
    print(f"Gesture mapping: {MAPPING_CSV.name}")


if __name__ == "__main__":
    main()
