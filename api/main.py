import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from ultralytics import YOLO

MODEL_PATH = os.getenv('MODEL_PATH', 'runs/detect/sign2text_asl/weights/best.pt')
API_KEY = os.getenv('API_KEY', '')

app = FastAPI(title='Sign2Text ASL YOLO API', version='1.0.0')
_model = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise RuntimeError(f'Model introuvable: {MODEL_PATH}')
        _model = YOLO(MODEL_PATH)
    return _model


def check_auth(x_api_key: str | None):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail='API key invalide')


def format_result(result) -> List[Dict[str, Any]]:
    names = result.names
    detections = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            'bbox_xyxy': [float(x) for x in box.xyxy[0].tolist()],
            'class_id': cls_id,
            'class_name': names.get(cls_id, str(cls_id)),
            'score': float(box.conf[0]),
        })
    return detections


@app.get('/health')
def health():
    return {'status': 'ok', 'model_path': MODEL_PATH}


@app.get('/model-info')
def model_info():
    model = get_model()
    return {'model_path': MODEL_PATH, 'classes': model.names}


@app.post('/predict-image')
async def predict_image(file: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    check_auth(x_api_key)
    if file.content_type not in {'image/jpeg', 'image/png', 'image/jpg'}:
        raise HTTPException(status_code=400, detail='Format accepte: JPEG ou PNG')

    suffix = Path(file.filename or 'image.jpg').suffix or '.jpg'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail='Image trop volumineuse, max 10MB')
        tmp.write(content)
        tmp_path = tmp.name

    try:
        model = get_model()
        results = model.predict(source=tmp_path, conf=0.25, verbose=False)
        detections = format_result(results[0])
        best = max(detections, key=lambda x: x['score']) if detections else None
        return {'filename': file.filename, 'detections': detections, 'translation': best['class_name'] if best else None}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post('/predict-batch')
async def predict_batch(files: List[UploadFile] = File(...), x_api_key: str | None = Header(default=None)):
    check_auth(x_api_key)
    outputs = []
    for f in files:
        result = await predict_image(f, x_api_key=x_api_key)
        outputs.append(result)
    return {'results': outputs}
