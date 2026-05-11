from pathlib import Path
from typing import Dict, Any
from zenml import step
from ultralytics import YOLO
import time


@step
def finetune_yolo(
    dataset: Dict[str, str],
    base_model: str,
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    seed: int,
) -> Dict[str, str]:
    model = YOLO(base_model)

    results = model.train(
        data=dataset["data_yaml"],
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=seed,
        project="runs/detect",
        name="sign2text_asl",
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"

    return {
        "best_model": str(best),
        "last_model": str(last),
        "run_dir": str(save_dir),
    }


@step
def evaluate_model(
    model_info: Dict[str, str],
    dataset: Dict[str, str],
    imgsz: int,
) -> Dict[str, Any]:
    model = YOLO(model_info["best_model"])
    data_yaml = dataset["data_yaml"]

    metrics = model.val(data=data_yaml, imgsz=imgsz, split="val")

    val_images_dir = Path(data_yaml).parent / "images" / "val"

    start = time.time()
    pred = model.predict(
        source=str(val_images_dir),
        imgsz=imgsz,
        verbose=False,
        save=False,
    )
    nb = len(pred)
    elapsed = max(time.time() - start, 1e-6)
    fps = nb / elapsed

    out = {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "fps_estimated": float(fps),
    }

    print("Evaluation:", out)
    return out


@step
def export_onnx(model_info: Dict[str, str], imgsz: int) -> str:
    model = YOLO(model_info["best_model"])
    onnx_path = model.export(format="onnx", imgsz=imgsz, simplify=True)
    return str(onnx_path)


@step
def register_model(
    model_info: Dict[str, str],
    metrics: Dict[str, Any],
    onnx_path: str,
) -> Dict[str, Any]:
    registry_record = {
        "best_model": model_info["best_model"],
        "onnx_model": onnx_path,
        "metrics": metrics,
        "promotion_gate": metrics.get("map50", 0) >= 0.70,
    }

    print("Registry record:", registry_record)
    return registry_record