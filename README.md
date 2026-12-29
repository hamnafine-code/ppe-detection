# Helmet and Safety Vest Detection for Workplace Safety

A computer vision system that detects workers in an image, checks whether each worker wears a **safety helmet** and a **safety vest**, and flags any worker missing either item. It is built with YOLOv8, rule-based per-worker compliance logic, and a Dockerized FastAPI service.

## Architecture

The Streamlit app and FastAPI endpoint each run YOLOv8 using the same trained
weights and share the compliance rules in `src/compliance.py`. Streamlit runs
inference directly and displays annotated results. FastAPI returns JSON to API
clients.

```mermaid
flowchart TD
    T["Training notebook"] --> W["Trained weights: api/best.pt"]
    U["Image upload"] --> S["Streamlit UI"]
    U --> A["FastAPI /predict"]
    S --> Y["YOLOv8 detection"]
    A --> Y
    W --> Y
    Y --> D["Person, helmet and vest detections"]
    D --> C["Compliance rules: match PPE to each person"]
    C --> S2["Streamlit: boxes, status and report"]
    C --> A2["FastAPI: per-worker JSON"]
```

## Features

- Fine-tuned YOLOv8 detector for Person, helmet, and vest
- Four training configurations compared on a held-out test split (baseline, YOLOv8s, 960 px input, stronger augmentation)
- Rule-based compliance: duplicate person removal, overlap-based helmet and vest matching, and zone checks
- FastAPI `/predict` endpoint that returns per-worker JSON
- Docker container for easy deployment

## Results

Test split (141 held-out images):

| Run | Precision | Recall | mAP50 |
|---|---|---|---|
| Baseline (YOLOv8n, 640 px) | 0.559 | 0.534 | 0.536 |
| E1 (YOLOv8s, 640 px) | 0.602 | 0.541 | 0.537 |
| E2 (YOLOv8n, 960 px) | 0.599 | 0.528 | 0.531 |
| E3 (augmentation) | 0.587 | 0.540 | 0.549 |

Per-class mAP50 (E3): Person 0.835, helmet 0.935, vest 0.902.

On a small hand-checked challenge set (16 images, visual estimates), the violation call was correct for about two in three images. Crowded and dim scenes are the main weaknesses. See the report for the full analysis.

![Challenge set results](results/summary_grid.jpg)

## Dataset

[PPE Helmet & Vest Detection Computer Vision Dataset](https://universe.roboflow.com/smart-cans/ppe-helmet-vest-detection-vou1p) by Smart Cans, Roboflow Universe. License: CC BY 4.0.

The dataset has 11 classes. This project uses Person, helmet, and vest for compliance.

## Project structure

```
api/          FastAPI service and Dockerfile
src/          Compliance logic (compliance.py)
notebooks/    Colab training notebook
results/      Metrics, challenge-set outputs, annotated images
challenge_set/ Evaluation photos (not included in the repo)
```

## Getting the model weights

The trained weights (`best.pt`) are not stored in this repo because of their size. Download `best.pt` from the training run in Google Drive (`ppe_project/runs/E3_yolov8n_aug/weights/`) and place it at:

```
api/best.pt
```

## Run with Docker

```bash
docker build -f api/Dockerfile -t ppe-api .
docker run -d -p 8000:8000 --name ppe ppe-api
```

## Try the API

```bash
curl -F "file=@your_photo.jpg" http://localhost:8000/predict
```

Example response (shortened):

```json
{
  "workers": 1,
  "violations": 1,
  "details": [
    {
      "person_id": 0,
      "bbox": [787.3, 111.4, 3447.5, 5612.8],
      "helmet": false,
      "vest": false,
      "violation": true,
      "reason": ["no_helmet", "no_vest"]
    }
  ]
}
```

## Training

The training notebook is in `notebooks/train_experiments.ipynb`. It runs on Google Colab with a T4 GPU. Each experiment saves its weights and `results.csv` to Google Drive.

## Limitations

- Each configuration was trained once, so small differences are not significant.
- The challenge set is small, and inference settings were tuned on it.
- Still images only. No video or multi-camera tracking.
- Performance drops on crowded, dim, and unusual-colour scenes.

## Credits

- Dataset: Smart Cans (Roboflow Universe), CC BY 4.0
- Detector: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## Author

Humna — Computer Vision final project
