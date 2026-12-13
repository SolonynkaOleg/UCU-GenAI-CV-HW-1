"""Resolve data and output paths independently of the notebook's working directory."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOMEWORKS = (
    "hw01_realnvp",
    "hw02_autoencoder",
    "hw03_vae",
    "hw04_gan",
)


@dataclass(frozen=True)
class HomeworkPaths:
    project: Path
    homework: Path
    data: Path
    outputs: Path

    @property
    def report(self) -> Path:
        return self.homework / "report.md"


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def prepare_paths(
    homework: str,
    *,
    data_root: str | Path | None = None,
    output_root: str | Path | None = None,
) -> HomeworkPaths:
    """Create a shared data cache and outputs isolated by homework.

    With output_root set, outputs live under output_root/homework, for example
    on mounted Google Drive. Relative paths are resolved from the project root.
    Importing this module alone does not create directories.
    """
    if homework not in HOMEWORKS:
        raise ValueError(f"Unknown homework {homework!r}. Choose from {HOMEWORKS}.")

    homework_dir = PROJECT_ROOT / homework
    data_dir = _resolve_path(data_root) if data_root is not None else PROJECT_ROOT / "data"
    output_dir = (
        _resolve_path(output_root) / homework
        if output_root is not None
        else homework_dir / "outputs"
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return HomeworkPaths(PROJECT_ROOT, homework_dir, data_dir, output_dir)
