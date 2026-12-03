"""
Project paths configuration for the coin-counter project.
"""

from datetime import datetime
from pathlib import Path

# Process start time. Every module logs to the same file per run.
_RUN_STARTED = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def get_project_root() -> Path:
    """
    Returns the absolute path to the repository root.

    Current structure:
    coin-counter/common/paths.py -> go up 1 level to reach coin-counter/
    """
    return Path(__file__).resolve().parents[1]


def get_logs_dir() -> Path:
    """Full path to the logs/ directory at the project root."""
    logs_dir = get_project_root() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_coin_counter_pipeline_log_path() -> Path:
    """Full path to the log file of the current run, named by its start time."""
    return get_logs_dir() / f"coin_counter_pipeline_{_RUN_STARTED}.log"


def get_outputs_dir() -> Path:
    """Full path to the outputs/ directory at the project root."""
    outputs_dir = get_project_root() / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return outputs_dir


# ---------------------------------------------------------------------------
# Data
# Reference coins under data/.
# REFERENCE_ORDER is the canonical denomination order used by the classifier.
# ---------------------------------------------------------------------------

REFERENCE_ORDER = [
    "1cent",
    "2cent",
    "5cent",
    "10cent",
    "20cent",
    "50cent",
    "1euro",
    "2euro",
]


def get_templates_dir() -> Path:
    """Full path to data/templates/, the averaged digit templates."""
    return get_project_root() / "data" / "templates"


def get_template_paths() -> list:
    """
    Ordered soft templates, one .npy per denomination.
    Collected into data/templates/ as <name>.npy.
    """
    folder = get_templates_dir()
    return [folder / f"{name}.npy" for name in REFERENCE_ORDER]


def get_reference_dir() -> Path:
    """Full path to data/references/, one photo per denomination."""
    return get_project_root() / "data" / "references"


def get_reference_path(name: str) -> Path:
    """Photo for one denomination, data/references/<name>.png."""
    return get_reference_dir() / f"{name}.png"

