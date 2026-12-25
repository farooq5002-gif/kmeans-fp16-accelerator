from pathlib import Path
from zipfile import ZipFile
import hashlib,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(d):
 return ''.join(f'{sha(p)}  {p.relative_to(d).as_posix()}\n' for p in sorted(d.rglob('*')) if p.is_file())

def stage(src, run):
    """Extract pinned public evidence into a new directory. Never reuse outputs."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sha(src) != "a2ec422917ad41dc33c319e28127812180ae8f7e5a1fcf2c79f9b792077ce885":
        raise RuntimeError("Unexpected baseline archive digest")
    run.mkdir(parents=True, exist_ok=False)
    d = run / 'historical'
    with ZipFile(src) as z:
        z.extractall(d)
    for folder in (d/'full/FP16-KMeans/replication', d/'review'):
        for original in folder.glob('*.py'):
            visible = src.with_name(original.name)
            if visible.read_bytes().replace(b'\r\n', b'\n') != original.read_bytes().replace(b'\r\n', b'\n'):
                raise RuntimeError(f"{visible.name} differs from the pinned source")
    (run/'source.sha256').write_text(inventory(d), encoding='utf8')
    (run/'evidence.sha256').write_text(sha(src)+'  '+src.name+'\n')
