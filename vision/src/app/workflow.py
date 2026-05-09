"""High-level workflow entrypoint."""

from __future__ import annotations

import logging

from .logging import log_step
from .session import WorkflowSession
from ..ui.qt import run_workflow_window

log = logging.getLogger(__name__)


def run(*, apply_lens_correction: bool = True) -> None:
    """Run the guided Qt workflow."""
    log_step(log, "Loading GUI")
    session = WorkflowSession(apply_lens_correction=apply_lens_correction)
    completed = run_workflow_window(session)
    if not completed:
        raise RuntimeError("El asistente se cerró antes de completar el flujo.")
    log_step(log, "Saving results")
    session.finalize()
    log.info("Workflow completed successfully.")
