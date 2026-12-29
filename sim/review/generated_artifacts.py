from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Iterator

from sim.security.output_writes import current_output_writer, staged_output_file

if TYPE_CHECKING:
    from sim.review.workspace import ReviewWorkspace

# This directory holds displaced evidence from an in-progress or failed swap.
LOCAL_REVIEW_PUBLICATION = ".oel-review-publishing"


def clear_generated_review_artifacts(review_dir: str | Path) -> None:
    """Remove plots and provenance tied to a review store being replaced."""

    root = Path(review_dir)
    index_path = root / "generated_artifacts.json"
    figures_dir = root / "figures"
    try:
        index_path.unlink()
    except FileNotFoundError:
        pass
    if figures_dir.is_symlink() or figures_dir.is_file():
        figures_dir.unlink()
    elif figures_dir.is_dir():
        shutil.rmtree(figures_dir)


@contextmanager
def staged_review_render(
    path: Path, *, writer: Any | None, companions: tuple[str, ...] = (),
) -> Iterator[Path]:
    """Publish review files only after the renderer and source checks succeed."""
    if writer is None and current_output_writer() is not None:
        with staged_output_file(path) as staged:
            yield staged
            for suffix in companions:
                with staged_output_file(path.with_suffix(suffix)) as companion:
                    shutil.copyfile(staged.with_suffix(suffix), companion)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".oel-review-render-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        yield staged
        for suffix in companions:
            staged.with_suffix(suffix).replace(path.with_suffix(suffix))
        staged.replace(path)


def assert_review_render_source(workspace: ReviewWorkspace, *, phase: str) -> None:
    try:
        workspace.assert_source_unchanged()
    except OSError as exc:
        raise ValueError(f"The review store changed while the {phase}; no artifact was recorded.") from exc


__all__ = ["clear_generated_review_artifacts"]
