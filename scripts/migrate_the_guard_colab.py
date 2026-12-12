"""Migrate THE GUARD Colab notebooks safely after renaming its Google Drive root.

In Colab:
  from google.colab import drive
  drive.mount("/content/drive")
  # Download/upload this file to /content/migrate_the_guard.py, then:
  # %run /content/migrate_the_guard.py

Creates timestamped backups and updates only notebook/code configuration branding.
Models, datasets, validation/test splits and historical metrics are not modified.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/THE_GUARD")
NOTEBOOKS = ROOT / "notebooks"
CONFIGS = ROOT / "configs"
REPLACEMENTS = (
    ("MyDrive/SENTINEL", "MyDrive/THE_GUARD"),
    ("MyDrive\\\\SENTINEL", "MyDrive\\\\THE_GUARD"),
    ("MyDrive\\SENTINEL", "MyDrive\\THE_GUARD"),
    ("Projects/SENTINEL", "Projects/THE_GUARD"),
    ("Projects\\\\SENTINEL", "Projects\\\\THE_GUARD"),
    ("Projects\\SENTINEL", "Projects\\THE_GUARD"),
    ("# SENTINEL", "# THE GUARD"),
    ("SENTINEL |", "THE GUARD |"),
    ("SENTINEL -", "THE GUARD -"),
    ("SENTINEL:", "THE GUARD:"),
    ("SENTINEL initialized", "THE GUARD initialized"),
    ('"project": "SENTINEL"', '"project": "THE GUARD"'),
    ("'project': 'SENTINEL'", "'project': 'THE GUARD'"),
)

def rewrite(value):
    if isinstance(value, str):
        for old, new in REPLACEMENTS:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [rewrite(item) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item) for key, item in value.items()}
    return value

def main():
    if not NOTEBOOKS.is_dir():
        raise RuntimeError(f"Notebooks folder missing: {NOTEBOOKS}; mount Google Drive first")
    notebooks = sorted(NOTEBOOKS.glob("*.ipynb"))
    if len(notebooks) < 9:
        raise RuntimeError(f"Expected at least 9 Colab notebooks, found {len(notebooks)}")
    candidates = notebooks + sorted(CONFIGS.glob("*.json"))
    updated = {}
    for path in candidates:
        original = json.loads(path.read_text(encoding="utf-8"))
        changed = rewrite(original)
        if changed != original:
            updated[path] = changed
    if not updated:
        print("Already migrated: no notebook/config changes needed")
        return
    backup = ROOT / "reports" / "branding_migration_backups" / datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")
    for path in updated:
        copy = backup / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
    for path, document in updated.items():
        temporary = path.with_name(path.name + ".migration_tmp")
        try:
            temporary.write_text(
                json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
            assert json.loads(temporary.read_text(encoding="utf-8")) == document
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print("[UPDATED]", path.relative_to(ROOT))
    print(f"Updated {len(updated)} files. Backup at {backup}")
    print("Trained models, data and historical metrics were not modified.")

if __name__ == "__main__":
    main()
