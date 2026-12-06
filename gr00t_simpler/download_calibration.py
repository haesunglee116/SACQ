"""Download and verify the SimplER Google calibration requests."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from sacq.gr00t import sha

URL = 'https://github.com/haesunglee116/SACQ/releases/download/simpler-google-v1/simpler_google_calibration.tar.gz'
ARCHIVE_SHA = 'e787ece3686f5843a87ee04492ee6e9121e73b57097182bf07b3877515004324'
MANIFEST_SHA = 'e9d22f34cba28bcbf96e297d7caed2faa2579fd15dc00f512ac5927045b087d4'


def records(root):
    manifest = root / 'manifest.json'
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError('SimplER calibration manifest checksum mismatch')
    splits = json.loads(manifest.read_text())['splits']
    expected = {row['file']: row['sha256'] for split in splits.values() for row in split}
    for name, digest in expected.items():
        if sha(root / name) != digest:
            raise ValueError(f'Calibration request checksum mismatch: {name}')
    return splits


def download(output):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ('.' + output.name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            if not output.is_dir():
                raise FileExistsError(output)
            if (output / 'manifest.json').is_file():
                records(output)
                return
            if any(output.iterdir()):
                raise ValueError(f'Choose an empty directory for SimplER calibration data: {output}')
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp)
            archive = stage / 'archive.tar.gz'
            subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(archive), URL], check=True)
            if sha(archive) != ARCHIVE_SHA:
                raise ValueError('SimplER calibration archive checksum mismatch')
            dest = stage / 'calibration'
            (dest / 'requests').mkdir(parents=True)
            with tarfile.open(archive, 'r:gz') as tar:
                for member in tar:
                    path = Path(member.name)
                    if not member.isfile() or not (path == Path('manifest.json') or
                            (path.parent == Path('requests') and path.suffix == '.msgpack')):
                        raise ValueError(f'Unexpected archive member: {member.name}')
                    with tar.extractfile(member) as src, (dest / path).open('xb') as dst:
                        shutil.copyfileobj(src, dst)
            records(dest)
            dest.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    download(args.output)
    print(f'Calibration data ready at {args.output}')


if __name__ == '__main__':
    main()
