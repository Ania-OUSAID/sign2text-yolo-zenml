import argparse
import zipfile
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slug', default='grassknoted/asl-alphabet')
    parser.add_argument('--output', default='data/raw')
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()
    print(f'Downloading Kaggle dataset: {args.slug}')
    api.dataset_download_files(args.slug, path=str(out), unzip=False)

    for z in out.glob('*.zip'):
        print(f'Extracting {z}')
        with zipfile.ZipFile(z, 'r') as zip_ref:
            zip_ref.extractall(out)
    print(f'Dataset ready in {out.resolve()}')


if __name__ == '__main__':
    main()
