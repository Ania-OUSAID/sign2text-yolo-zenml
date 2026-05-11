from src.utils.config import load_config
from src.pipelines.training_pipeline import sign2text_training_pipeline


if __name__ == '__main__':
    cfg = load_config('configs/project.yaml')
    sign2text_training_pipeline(config=cfg)
