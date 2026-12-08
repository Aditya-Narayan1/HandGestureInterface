"""Train a compact landmark classifier and evaluate with whole-subject holdout."""
import glob, json, os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def main():
    paths = glob.glob("data/recordings/*.csv")
    if not paths: raise SystemExit("No recordings yet. Run scripts/record.py for both teammates first.")
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).dropna()
    if data.subject.nunique() < 2:
        raise SystemExit("Need at least two distinct subject IDs for a subject-disjoint evaluation.")
    xcols = ["f{:02d}".format(i) for i in range(63)]
    X, y, groups = data[xcols].to_numpy(), data.label.astype(str).to_numpy(), data.subject.to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=max(1 / data.subject.nunique(), 0.25), random_state=42)
    tr, te = next(splitter.split(X, y, groups))
    if set(groups[tr]) & set(groups[te]): raise RuntimeError("Subject leakage detected")
    model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                     class_weight="balanced_subsample", n_jobs=-1, random_state=42))
    model.fit(X[tr], y[tr]); pred = model.predict(X[te])
    os.makedirs("models", exist_ok=True); os.makedirs("reports/generated", exist_ok=True)
    joblib.dump({"model": model, "labels": sorted(set(y)), "features": xcols}, "models/gesture_rf.joblib")
    report = {"evaluation": "subject-disjoint GroupShuffleSplit; random_state=42",
              "train_subjects": sorted(set(groups[tr])), "test_subjects": sorted(set(groups[te])),
              "subject_overlap": sorted(set(groups[tr]) & set(groups[te])),
              "train_frames": int(len(tr)), "test_frames": int(len(te)),
              "labels": sorted(set(y)), "frame_accuracy": float(accuracy_score(y[te], pred)),
              "classification_report": classification_report(y[te], pred, output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(y[te], pred, labels=sorted(set(y))).tolist(),
              "limitation": "Frame accuracy is not early gesture accuracy; recordings from one held-out subject are a small pilot."}
    with open("reports/generated/subject_holdout.json", "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
