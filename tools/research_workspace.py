"""Restore the historical src layout in a separate workspace for frozen research runs."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def create_workspace(output, root=ROOT):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError('Choose a workspace outside the project to avoid recursive shared directories')
    if output.exists():
        raise FileExistsError('Choose a new workspace directory')
    output.mkdir(parents=True)
    target = output / 'src'
    target.mkdir()
    for folder in ('src', 'research'):
        for path in sorted((root / folder).glob('*.py')):
            destination = target / path.name
            if destination.exists():
                raise ValueError('Duplicate source module: ' + path.name)
            shutil.copyfile(path, destination)
    if (root / 'app').is_dir():
        shutil.copytree(root / 'app', output / 'app', ignore=shutil.ignore_patterns('__pycache__', '.DS_Store'))
    for name in ('data', 'models', 'runs', 'third_party', '.venv-mac'):
        if (root / name).exists():
            (output / name).symlink_to(root / name, target_is_directory=True)
    print('Restored historical source layout:', output)
    print('Data, models, runs, the vendored runtime and the environment are shared with the original project.')
    print('Research scripts can write to the shared runs directory; existing protocol locks still apply.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    create_workspace(args.output)
