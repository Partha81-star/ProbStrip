"""Download model weights for a deployment build.

A clone without Git LFS holds ~130-byte pointer files instead of weights. Run
``python -m server.fetch_checkpoints`` (the Dockerfile does) to replace them with
the real files from the repository's LFS storage.
"""

from __future__ import annotations

import logging
import sys

from server.models import (
    APP_ROOT,
    FRACTURE_CHECKPOINT,
    PNEUMONIA_CHECKPOINT,
    RETINAL_CHECKPOINT,
    ensure_checkpoint,
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    missing = []
    for path in (RETINAL_CHECKPOINT, FRACTURE_CHECKPOINT, PNEUMONIA_CHECKPOINT):
        name = path.relative_to(APP_ROOT).as_posix()
        try:
            ensure_checkpoint(path)
            print(f"ready    {name} ({path.stat().st_size / 1e6:.1f} MB)")
        except FileNotFoundError:
            missing.append(name)
            print(f"MISSING  {name}")
    if missing:
        print("Some model weights could not be fetched; those workflows will report an error.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
