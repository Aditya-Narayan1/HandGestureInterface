# Gesture Recognition Interface

The project includes a static browser frontend in `site/`. It runs locally in a browser and can be deployed to GitHub Pages. YOLOv8, MediaPipe landmarks, and the INT8 PTQ MLP run client-side; camera frames are not uploaded.

The Python training pipeline still uses your Desktop **Hand Gesture Dataset Numero**. The web page shows MediaPipe's common gestures (fist, open palm, victory, and others) separately from the custom Numero A–Z classifier.

## Model choice

The classifier is a 42-input MLP (21 x/y points, two hidden layers of 128 and 64 units) rather than a large image CNN. The supplied set has only 526 annotated examples, so training an image network from scratch would be a poor match; this classifier trains directly on the provided point labels and is only 66 KB before PTQ. YOLOv8n handles localization, while MediaPipe landmark confirmation rejects unsupported detections. Once more videos are available, a causal temporal model can be added for moving gestures and early decisions.

## Open the web frontend from VS Code

1. Open `C:\Users\adity\Desktop\GestureInterfaceDLAC` as the VS Code folder.
2. Open `app.py` and click the **Run Code** button (or press **Ctrl+Alt+N**).
3. A localhost page opens in your browser. Click **Start camera**, allow camera access, and click **Turn camera off** when finished.

The workspace settings route Code Runner to `.venv\Scripts\python.exe` and run it as a separate process, not inside the interactive Python prompt. The Python script only starts a local static-file server; gesture inference runs in the browser.

## Publish on GitHub Pages

Create the GitHub repository from this `GestureInterfaceDLAC` project folder and set **Settings → Pages → GitHub Actions**. The included workflow publishes `site/`. `.gitignore` leaves the local virtual environment and bulky image/video copies out of Git; it keeps the compact Numero keypoint archive, source scripts, reports, trained models, and browser site.

## Dataset and training 

The project reads `C:\Users\adity\Desktop\Hand Gesture Dataset Numero` directly. Image filenames now include readable gesture names while alphabet folders and labels preserve the classifier's class order. `gesture_name_mapping.csv` records the name mapping, and the original workbook is backed up. Its workbook gives 21 xy landmarks for each image. Preparation kept 526 rows with valid image/landmark coordinates across 26 letters; it copied those images into `data/numero_yolo` to create a reproducible YOLOv8 detection split and saved normalized landmark features in `data/numero_keypoints.npz`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\prepare_numero_dataset.py
```

For GPU training, install CUDA-enabled PyTorch, torchvision, and Ultralytics in `.venv` using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then run:

```powershell
.\.venv\Scripts\python.exe scripts\train_yolov8_hand.py
.\.venv\Scripts\python.exe scripts\train_keypoint_classifier.py
.\.venv\Scripts\python.exe scripts\quantize_keypoint_ptq.py
```

YOLO hand boxes are derived from the workbook's keypoints. MediaPipe supplies hand landmarks and common gesture predictions; the custom PTQ MLP classifies the Numero pose. The web page runs the YOLO and INT8 ONNX files through ONNX Runtime Web, so it does not need PyTorch or a backend server.

## Results and limits

- Landmark MLP: **84.62%** on a 104-image stratified holdout from 526 annotations. MediaPipe on those held-out images, after correcting for the source's mirrored coordinate convention, classified 85/100 detected hands correctly; it found hands in 100/104 images. B/open-palm was 3/3 and A/fist-like 4/4 in that small set. PTQ preserved 84.62% and reduced the classifier from 66 KB to 28.5 KB.
- This split is image-level. The dataset contains no subject IDs, so the score is not subject-independent and can overstate performance on new users.
- The first YOLOv8 run uses pseudo-boxes derived from hand landmarks. Its validation set is also a random image split, not a new-user evaluation. Read `models/yolo_training/numero_hand/results.csv` for the latest detector metrics.
- YOLOv8 final validation on that image split: mAP50 **0.614**, mAP50–95 **0.270**, precision **0.771**, recall **0.452**. MediaPipe is retained as the final detector because this YOLO training set is small.
- The Desktop video extraction/CSV was also checked: it contains only six MP4s (five labels for folder 1 and one `fist` clip for folder 2), despite the CSV listing 15 sets. Its sampled frames are in `reports/video_dataset_manifest.csv`; use them as supplementary video data, not as a subject-disjoint test.
- The dataset contains photographed alphabet poses and no gesture-onset timing. The in-browser frame-processing figure is not a measured camera-onset-to-action p95; that SLO still needs labeled webcam recordings and camera-loop timing.

## Team split

- Teammate A: check webcam predictions across A–Z, collect errors by letter, and capture new sessions with anonymous subject IDs.
- Teammate B: inspect YOLO boxes under clutter and lighting changes, record camera-loop p95, and compare FP32 with INT8.
- Together: create a subject-disjoint recording set and add temporal labels for J/Z and gesture onset.
