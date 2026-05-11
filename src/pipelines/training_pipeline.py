from typing import Dict, Any

from zenml import pipeline

from src.steps.data_steps import load_and_validate_data, prepare_yolo_dataset
from src.steps.train_steps import finetune_yolo, evaluate_model, export_onnx, register_model


@pipeline
def sign2text_training_pipeline(config: Dict[str, Any]) -> None:
    raw_data_dir = load_and_validate_data(
        raw_data_dir=config["raw_data_dir"]
    )

    dataset = prepare_yolo_dataset(
        raw_data_dir=raw_data_dir,
        yolo_data_dir=config["yolo_data_dir"],
        max_images_per_class=config["train"]["max_images_per_class"],
    )

    model_info = finetune_yolo(
        dataset=dataset,
        base_model=config["train"]["base_model"],
        epochs=config["train"]["epochs"],
        imgsz=config["train"]["imgsz"],
        batch=config["train"]["batch"],
        patience=config["train"]["patience"],
        seed=config["train"]["seed"],
    )

    metrics = evaluate_model(
        model_info=model_info,
        dataset=dataset,
        imgsz=config["train"]["imgsz"],
    )

    onnx_path = export_onnx(
        model_info=model_info,
        imgsz=config["train"]["imgsz"],
    )

    register_model(
        model_info=model_info,
        metrics=metrics,
        onnx_path=onnx_path,
    )