"""Keep COMBO's requested low render quality through controller setup."""
import os
from pathlib import Path

source = Path(os.environ['COMBO_CONTROLLER_SOURCE'])
old = '''                          {"$type": "set_render_quality",
                           "render_quality": 5}])'''
new = '''                          {"$type": "set_render_quality",
                           "render_quality": 0 if os.environ.get("COMBO_LOW_QUALITY") == "1" else 5}])'''
body = source.read_text()
if old not in body:
    raise RuntimeError('Expected render-quality assignment missing; no edit made')
if body.count(old) != 1:
    raise RuntimeError('Ambiguous render-quality assignment; no edit made')
backup = source.with_name(source.name + '.before_low_quality_fix')
if backup.exists():
    raise RuntimeError(f'Backup already exists: {backup}')
backup.write_text(body)
source.write_text(body.replace(old, new))
assert new in source.read_text()
print(f'patched={source} backup={backup}')
