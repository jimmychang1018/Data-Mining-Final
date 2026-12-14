"""Publish prepared sensor arrays before their manifest, without replacing user files."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile


CACHE_FILES = ("train.npy", "test.npz", "preprocessing.json")


@contextmanager
def stage_cache(output_dir: Path):
    output_dir = Path(output_dir)
    for name in CACHE_FILES:
        if (output_dir / name).exists():
            raise FileExistsError(f"Prepared file already exists: {output_dir / name}; choose a new output directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # WADI also supports writing next to its raw CSVs on an external volume.
    parent = output_dir if output_dir.is_dir() else output_dir.parent
    with tempfile.TemporaryDirectory(dir=parent, prefix=".prepare-") as temporary:
        staging = Path(temporary)
        yield staging
        for name in CACHE_FILES:
            if not (staging / name).is_file():
                raise FileNotFoundError(f"Prepared cache is missing {name}")

        if not output_dir.exists():
            staging.rename(output_dir)
            return

        # A pre-existing data directory may contain raw files. Reserve each name
        # exclusively, then replace each reservation with its complete staged file.
        with ExitStack() as rollback:
            for name in CACHE_FILES:
                target = output_dir / name
                target.touch(exist_ok=False)
                rollback.callback(target.unlink, missing_ok=True)
                (staging / name).replace(target)
            rollback.pop_all()
