"""Zip the executed notebooks, model artifacts and outputs for download.

Run AFTER all three notebooks have been executed and saved:  python scripts/package_results.py    (run from the project root)
"""
import os
import zipfile

WANTED = ['EDA.ipynb', 'Build and train model.ipynb', 'Inference.ipynb', 'model_architecture.json',
          'model_weights.h5', 'inference_config.json']
SKIP = {'cache', 'checkpoints'}


def main():
    wanted = list(WANTED)
    for folder, dirs, files in os.walk('outputs'):
        dirs[:] = [d for d in dirs if d not in SKIP]
        wanted += [os.path.join(folder, f) for f in files]
    missing = []
    with zipfile.ZipFile('submission_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in wanted:
            if os.path.exists(path):
                archive.write(path)
            else:
                missing.append(path)
    for path in missing:
        print('MISSING:', path)
    print('submission_results.zip written ({:.1f} MB)'.format(os.path.getsize('submission_results.zip') / 1e6))


if __name__ == '__main__':
    main()
