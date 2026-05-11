from pathlib import Path
from typing import Dict
from zenml import step
import subprocess


@step
def load_and_validate_data(raw_data_dir: str) -> str:
    raw = Path(raw_data_dir)
    if not raw.exists():
        raise FileNotFoundError(f'Dossier raw introuvable: {raw}. Lance scripts/download_kaggle.py')
    return str(raw)


@step
def prepare_yolo_dataset(raw_data_dir: str, yolo_data_dir: str, max_images_per_class: int) -> Dict[str, str]:
    cmd = [
        'python', 'scripts/prepare_asl_yolo.py',
        '--raw', raw_data_dir,
        '--out', yolo_data_dir,
        '--max-per-class', str(max_images_per_class),
    ]
    subprocess.run(cmd, check=True)
    data_yaml = str(Path(yolo_data_dir) / 'data.yaml')
    return {'data_yaml': data_yaml, 'dataset_dir': yolo_data_dir}
