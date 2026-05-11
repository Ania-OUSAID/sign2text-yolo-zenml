import argparse
import random
import shutil
from pathlib import Path
from typing import List
import yaml

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
DEFAULT_CLASSES = [
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','del','nothing','space'
]


def find_train_root(raw: Path) -> Path:
    candidates = [raw / 'asl_alphabet_train' / 'asl_alphabet_train', raw / 'asl_alphabet_train', raw]
    for c in candidates:
        if c.exists() and any((c / cls).exists() for cls in DEFAULT_CLASSES):
            return c
    for c in raw.rglob('*'):
        if c.is_dir() and sum((c / cls).exists() for cls in DEFAULT_CLASSES) >= 20:
            return c
    raise FileNotFoundError('Impossible de trouver le dossier asl_alphabet_train avec les classes ASL.')


def reset_dirs(out: Path):
    for split in ['train', 'val', 'test']:
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)


def split_images(images: List[Path], val_ratio: float, test_ratio: float, seed: int):
    rnd = random.Random(seed)
    images = images[:]
    rnd.shuffle(images)
    n = len(images)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test = images[:n_test]
    val = images[n_test:n_test+n_val]
    train = images[n_test+n_val:]
    return {'train': train, 'val': val, 'test': test}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', default='data/raw')
    parser.add_argument('--out', default='data/yolo_asl')
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--test-ratio', type=float, default=0.05)
    parser.add_argument('--max-per-class', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    root = find_train_root(raw)
    print(f'ASL train root: {root}')
    reset_dirs(out)

    counts = {'train': 0, 'val': 0, 'test': 0}
    class_to_id = {name: i for i, name in enumerate(DEFAULT_CLASSES)}

    for cls in DEFAULT_CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            print(f'Classe absente ignoree: {cls}')
            continue
        imgs = [p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        imgs = sorted(imgs)[:args.max_per_class]
        parts = split_images(imgs, args.val_ratio, args.test_ratio, args.seed)

        for split, paths in parts.items():
            for img in paths:
                safe_name = f'{cls}_{img.name}'
                dst_img = out / 'images' / split / safe_name
                dst_label = out / 'labels' / split / f'{Path(safe_name).stem}.txt'
                shutil.copy2(img, dst_img)
                # Annotation YOLO: class cx cy w h. Ici la boîte couvre l'image entière.
                dst_label.write_text(f'{class_to_id[cls]} 0.5 0.5 1.0 1.0\n')
                counts[split] += 1

    data_yaml = {
        'path': str(out.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {i: name for i, name in enumerate(DEFAULT_CLASSES)},
    }
    with open(out / 'data.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    print('Preparation terminee:', counts)
    print(f'Fichier data.yaml: {(out / "data.yaml").resolve()}')


if __name__ == '__main__':
    main()
