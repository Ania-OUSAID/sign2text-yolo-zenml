# Sign2Text — YOLOv8 + ZenML + FastAPI

Projet M2 Deep Learning/MLOps : reconnaissance de signes ASL alphabet à partir du dataset Kaggle `grassknoted/asl-alphabet`.

> Note importante : ce dataset est initialement un dataset de classification d'images, organisé en dossiers de classes. Pour l'aligner avec le sujet YOLO detection, le script de préparation génère automatiquement une annotation YOLO par image avec une bounding box couvrant l'image entière. Cela permet d'obtenir une API `image -> bbox + classe + score` conforme au sujet. Pour une version plus robuste, remplacez ces boîtes automatiques par des annotations Roboflow/Label Studio.

## 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Configurer Kaggle

Créez un token Kaggle depuis Account > Create New API Token, puis :

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Ou utilisez les variables `KAGGLE_USERNAME` et `KAGGLE_KEY`.

## 3. Télécharger la data

```bash
python scripts/download_kaggle.py --slug grassknoted/asl-alphabet --output data/raw
```

## 4. Préparer au format YOLO

```bash
python scripts/prepare_asl_yolo.py --raw data/raw --out data/yolo_asl --max-per-class 1200
```

Le script génère :

```text
data/yolo_asl/
  images/train, images/val, images/test
  labels/train, labels/val, labels/test
  data.yaml
```

## 5. Lancer le pipeline ZenML

```bash
zenml init
zenml integration install mlflow -y
zenml experiment-tracker register mlflow_tracker --flavor=mlflow
zenml stack register local_mlflow_stack -a default -o default -e mlflow_tracker --set
python run_pipeline.py
```

## 6. Lancer l'API

Après entraînement, copiez le chemin du `best.pt` affiché par YOLO puis :

```bash
export MODEL_PATH=runs/detect/train/weights/best.pt
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Tester :

```bash
curl -X POST "http://localhost:8000/predict-image" \
  -F "file=@example.jpg"
```

## Livrables couverts

- Pipeline ZenML avec steps : chargement/validation, préparation YOLO, fine-tuning, évaluation, export ONNX, registry metadata.
- Fine-tuning YOLOv8 pré-entraîné.
- Évaluation mAP@50, mAP@50-95, précision, rappel et FPS estimé.
- Export ONNX.
- API FastAPI `image in -> bbox/classes/scores out`.
