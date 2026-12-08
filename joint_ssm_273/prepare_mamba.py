"""Install only the pinned Mamba Python kernels locally. No build or root access."""
import argparse
import hashlib
from pathlib import Path
import tarfile
import tempfile
import urllib.request

REV = 'e9594ce1c732d97440f0332fdc43170a2294dbfa'
BASE = Path(__file__).resolve().parent / 'mamba_ssm'


def install(src):
    with tarfile.open(src, 'r:gz') as archive:
        for info in archive:
            if not info.isfile():
                continue
            name = info.name.partition('/')[2]
            if name == 'LICENSE':
                rel = Path('LICENSE')
            elif name.startswith('mamba_ssm/') and name.endswith('.py'):
                rel = Path(name).relative_to('mamba_ssm')
                if rel.parts[0] not in ('ops', 'distributed', 'utils') and rel.as_posix() not in (
                        'modules/mamba2.py', 'modules/mamba3.py'):
                    continue
            else:
                continue
            if '..' in rel.parts or rel.is_absolute():
                raise ValueError(rel)
            path = BASE / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(info).read())
    for mod in ('mamba2', 'mamba3'):
        if not (BASE / 'modules' / (mod + '.py')).is_file():
            raise ValueError('Incomplete upstream archive')
    (BASE / 'modules/__init__.py').write_text('')
    (BASE / '__init__.py').write_text("__version__ = '2.3.2.post1'\n")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, help='Local copy of the pinned GitHub tar.gz')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        src = args.archive or Path(tmp) / 'mamba.tar.gz'
        if args.archive is None:
            urllib.request.urlretrieve('https://codeload.github.com/state-spaces/mamba/tar.gz/' + REV, src)
        if hashlib.sha256(src.read_bytes()).hexdigest() != 'e2384aacc82612f33cae5a52929f2c7ac300cebf3d2d45a042f03befa0f3e8a6':
            raise ValueError('Mamba archive SHA256 mismatch. Check REV and download source.')
        install(src)
    print('Mamba-2 and Mamba-3 SISO sources ready', REV)
