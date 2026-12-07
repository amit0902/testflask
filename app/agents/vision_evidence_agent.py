"""Vision Evidence Agent: retrieve stored incident media; never run CV inference."""
from pathlib import Path
import re
import sqlite3
import os
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "Westlake.db"
INCIDENT_ID_PATTERN = re.compile(r"^INC-[A-Za-z0-9T]+-[A-Fa-f0-9]+$")


def _resolve_static_media(stored_path: str | None, project_root: Path) -> dict:
    """Resolve a stored path or /static URL to a real file under project static/."""
    unavailable = {
        "available": False,
        "path": None,
        "url": None,
    }
    if not stored_path or not isinstance(stored_path, str):
        return {**unavailable, "error": "Path is empty"}

    # Normalize DB paths that may have been stored as Windows paths or web URLs.
    normalized = stored_path.strip().replace("\\", "/")
    if not normalized:
        return {**unavailable, "error": "Path is empty"}

    static_root = (project_root / "static").resolve()
    if normalized.startswith("/static/"):
        normalized = normalized[len("/static/"):]
        candidate = static_root / normalized
    elif normalized.startswith("static/"):
        candidate = project_root / normalized
    else:
        raw = Path(normalized)
        candidate = raw if raw.is_absolute() else project_root / raw

    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(static_root)
    except (OSError, RuntimeError, ValueError):
        return {
            **unavailable,
            "error": "File missing or path is outside static/",
        }

    if not resolved.is_file():
        return {**unavailable, "error": "Not a file"}

    relative = resolved.relative_to(static_root).as_posix()
    return {
        "available": True,
        "path": resolved.as_posix(),
        "relative_path": f"static/{relative}",
        "url": f"/static/{relative}",
        "filename": resolved.name,
        "size_bytes": resolved.stat().st_size,
    }


def execute_vision_evidence_agent(
    incident_id: str,
    db_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict:
    """Fetch original and annotated evidence from DB-backed static paths.

    This agent only retrieves existing files. It does not perform detection,
    annotation, copying, or image/video analysis.
    """
    root = Path(project_root or PROJECT_ROOT).resolve()
    database = Path(
        db_path or os.environ.get("MAIP_DB_PATH", DEFAULT_DB_PATH)
    ).resolve()

    if not isinstance(incident_id, str) or not INCIDENT_ID_PATTERN.fullmatch(incident_id):
        return {
            "status": "failed",
            "agent": "Vision Evidence Agent",
            "incident_id": incident_id,
            "error": "Invalid incident_id",
        }

    try:
        with sqlite3.connect(str(database), timeout=20) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 20000")
            row = conn.execute(
                "SELECT incident_id, inspection_id, asset_id, defect_type, input_type, "
                "source_filename, detection_count, original_media_path, "
                "annotated_media_path, detections_json, video_summary_json "
                "FROM incident_repository WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
    except sqlite3.Error as exc:
        return {
            "status": "failed",
            "agent": "Vision Evidence Agent",
            "incident_id": incident_id,
            "error": f"Database error: {exc}",
        }

    if row is None:
        return {
            "status": "failed",
            "agent": "Vision Evidence Agent",
            "incident_id": incident_id,
            "error": "Incident not found",
        }

    incident = dict(row)
    original = _resolve_static_media(incident.pop("original_media_path"), root)
    annotated = _resolve_static_media(incident.pop("annotated_media_path"), root)
    available = original["available"] and annotated["available"]
    try:
        detections = json.loads(incident.get("detections_json") or "[]")
        if not isinstance(detections, list): detections = []
    except (TypeError, json.JSONDecodeError):
        detections = []
    scores = []
    for detection in detections:
        if not isinstance(detection, dict): continue
        try:
            raw = detection.get("confidence", detection.get("score"))
            if raw is not None: scores.append(float(raw))
        except (TypeError, ValueError): pass
    incident["model_confidence"] = max(scores) if scores else None

    return {
        "status": "completed" if available else "completed_with_warnings",
        "agent": "Vision Evidence Agent",
        "incident_id": incident_id,
        "incident": incident,
        "evidence": {"original": original, "annotated": annotated},
        "evidence_refs": [
            item["relative_path"]
            for item in (original, annotated)
            if item.get("available")
        ],
        "warnings": [
            item["error"]
            for item in (original, annotated)
            if not item["available"]
        ],
    }
