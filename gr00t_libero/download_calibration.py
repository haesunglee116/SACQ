"""Download and verify the public LIBERO calibration requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from .pipeline import sha
from tools.verify_calibration_data import verify

DATA = Path(__file__).resolve().parents[1] / 'data/libero_calibration'


def fetch_suite(output, archive, manifest):
    suite = archive['suite']
    target = output / suite
    if target.exists():
        status = verify(output, manifest, [suite])
        if status['errors']:
            raise ValueError(status['errors'][0])
        return
    with tempfile.TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        compressed = stage / 'archive.tar.gz'
        print(f'Downloading {suite}', flush=True)
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--output', str(compressed), archive['url']], check=True)
        if sha(compressed) != archive['sha256']:
            raise ValueError(f'{suite} archive checksum mismatch')
        expected = {r['file']: r for r in manifest['suites'][suite]['records']}
        with tarfile.open(compressed, 'r:gz') as tar:
            for member in tar:
                if member.name not in expected:
                    continue
                dest = stage / member.name
                if (not member.isfile() or member.size != expected[member.name]['size']
                        or not dest.resolve().is_relative_to(stage / suite)):
                    raise ValueError(f'Invalid calibration member: {member.name}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, dest.open('xb') as sink:
                    shutil.copyfileobj(source, sink)
        status = verify(stage, manifest, [suite])
        if status['errors']:
            raise ValueError(status['errors'][0])
        (stage / suite).rename(target)


def fetch(output, archives, manifest):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(fetch_suite, output, archive, manifest) for archive in archives]
            for job in jobs:
                job.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    fetch(args.output, json.loads((DATA/'archives.json').read_text())['archives'], json.loads((DATA/'manifest.json').read_text()))
    print(f'Calibration data ready at {args.output}')


if __name__ == '__main__':
    main()
