from functools import wraps
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid
import sqlite3
import os
import re

from flask import Flask, render_template, render_template_string, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename

from services.visual_inspection_service import inspect_image, inspect_video

PROJECT_ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.secret_key = "replace-this-with-a-secure-random-secret"

# Demo credentials only; replace with persistent users and password hashing.
ROLE_PASSWORDS = {"user": "user", "admin": "admin"}
INSPECTION_OUTPUT_DIR = PROJECT_ROOT / "static" / "inspection_results"
INCIDENT_DIR = INSPECTION_OUTPUT_DIR / "incident"

# SQLite database path. Override with MAIP_DB_PATH if required.
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.environ.get("MAIP_DB_PATH", DATABASE_DIR / "Westlake.db")).resolve()
INSPECTION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INCIDENT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


def get_db_connection():
    """Return a SQLite connection to the configured Westlake database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 20000")
    return conn


def initialize_database():
    """Create the incident table if missing and add portal workflow columns safely."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incident_repository (
                incident_id TEXT PRIMARY KEY,
                inspection_id TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                asset_id TEXT,
                defect_type TEXT NOT NULL,
                input_type TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                detection_count INTEGER NOT NULL DEFAULT 0,
                confidence_threshold REAL NOT NULL,
                original_media_path TEXT NOT NULL,
                annotated_media_path TEXT NOT NULL,
                detections_json TEXT NOT NULL DEFAULT '[]',
                video_summary_json TEXT,
                inspection_status TEXT NOT NULL DEFAULT 'pending_review',
                investigation_status TEXT NOT NULL DEFAULT 'not_started',
                created_by TEXT,
                operator_decision TEXT,
                operator_reviewed_by TEXT,
                operator_submitted_at_utc TEXT,
                operator_review_comments TEXT,
                admin_reviewed_by TEXT,
                admin_reviewed_at_utc TEXT,
                admin_review_comments TEXT,
                admin_decision TEXT
            )
        """)
        existing = {row["name"] for row in conn.execute(
            "PRAGMA table_info(incident_repository)"
        ).fetchall()}
        additions = {
            "operator_decision": "TEXT",
            "operator_reviewed_by": "TEXT",
            "operator_submitted_at_utc": "TEXT",
            "operator_review_comments": "TEXT",
            "admin_reviewed_by": "TEXT",
            "admin_reviewed_at_utc": "TEXT",
            "admin_review_comments": "TEXT",
            "admin_decision": "TEXT",
        }
        for column, sql_type in additions.items():
            if column not in existing:
                conn.execute(
                    f"ALTER TABLE incident_repository ADD COLUMN {column} {sql_type}"
                )
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_incident_repository_admin_queue
            ON incident_repository(inspection_status, operator_submitted_at_utc)
        """)


def insert_incident_db(metadata):
    """Persist an incident row while retaining its JSON evidence sidecar."""
    evidence = metadata.get("evidence", {})
    detections = metadata.get("detections", [])
    video_summary = metadata.get("video_summary")
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO incident_repository (
                incident_id, inspection_id, created_at_utc, asset_id,
                defect_type, input_type, source_filename, detection_count,
                confidence_threshold, original_media_path, annotated_media_path,
                detections_json, video_summary_json, inspection_status,
                investigation_status, created_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            metadata["incident_id"], metadata["inspection_id"],
            metadata["created_at_utc"], metadata.get("asset_id"),
            metadata["defect_type"], metadata["input_type"],
            metadata["source_filename"], metadata["detection_count"],
            metadata["confidence_threshold"], evidence.get("original_media", ""),
            evidence.get("annotated_media", ""),
            json.dumps(detections, ensure_ascii=False),
            json.dumps(video_summary, ensure_ascii=False) if video_summary is not None else None,
            metadata["inspection_status"], metadata["investigation_status"],
            metadata.get("created_by"),
        ))


# Initialize schema at application startup.
initialize_database()

INVESTIGATION_AGENT_NAMES = [
    "Inspection / Vision Evidence Agent",
    "Knowledge Agent",
    "Root Cause Agent",
    "Maintenance History Agent",
    "Troubleshooting Guide Agent",
    "Equipment Manual Agent",
    "Investigation Reporting Agent",
]


def _safe_project_media_path(stored_path):
    """Resolve DB media paths safely; never accept paths outside this project."""
    if not stored_path:
        return None
    candidate = Path(stored_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(PROJECT_ROOT.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def execute_vision_evidence_agent(incident_id, investigation_id, agent_run_id):
    """Inspect stored media technically and assemble traceable visual evidence.

    This agent does not infer root cause. Defect detections are read from the
    approved inspection output; OpenCV supplies media/frame quality evidence.
    """
    started = datetime.now(timezone.utc)
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Vision Evidence Agent requires opencv-python and numpy") from exc

    with get_db_connection() as conn:
        run = conn.execute("SELECT * FROM investigation_agent_runs WHERE agent_run_id=?", (agent_run_id,)).fetchone()
        incident_row = conn.execute("SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)).fetchone()
        if not run or not incident_row:
            raise ValueError("Agent run or incident record was not found")
        conn.execute("UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, error_message=NULL WHERE agent_run_id=?",
                     (started.isoformat(), agent_run_id))
        conn.execute("UPDATE investigation_analysis SET investigation_status='running', active_agent=?, workflow_progress=10, started_at_utc=COALESCE(started_at_utc,?) WHERE investigation_id=?",
                     ("Inspection / Vision Evidence Agent", started.isoformat(), investigation_id))

    incident = dict(incident_row)
    try:
        detections = json.loads(incident.get("detections_json") or "[]")
        if not isinstance(detections, list): detections = []
    except (TypeError, json.JSONDecodeError):
        detections = []

    media = {}
    for role, field in (("original", "original_media_path"), ("annotated", "annotated_media_path")):
        stored = incident.get(field) or ""
        resolved = _safe_project_media_path(stored)
        media[role] = {"stored_path": stored, "resolved": str(resolved.relative_to(PROJECT_ROOT)) if resolved else None,
                       "available": bool(resolved and resolved.is_file()),
                       "size_bytes": resolved.stat().st_size if resolved and resolved.is_file() else None}

    original = _safe_project_media_path(incident.get("original_media_path"))
    technical = {"input_type": incident.get("input_type"), "width": None, "height": None,
                 "duration_seconds": None, "fps": None, "sampled_frames": [], "image_quality": None}
    warnings = []
    if not original or not original.is_file():
        warnings.append("Original media missing or path outside project root; visual inspection unavailable.")
    elif incident.get("input_type") == "image":
        image = cv2.imread(str(original))
        if image is None:
            warnings.append("Original image could not be decoded by OpenCV.")
        else:
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            technical.update({"width": int(w), "height": int(h),
                "image_quality": {"mean_brightness": round(float(gray.mean()), 2),
                                 "contrast_stddev": round(float(gray.std()), 2),
                                 "laplacian_variance_blur_indicator": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)}})
    elif incident.get("input_type") == "video":
        cap = cv2.VideoCapture(str(original))
        if not cap.isOpened():
            warnings.append("Original video could not be opened by OpenCV.")
        else:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total / fps if fps > 0 else None
            technical.update({"width": w, "height": h, "fps": round(fps, 3), "frame_count": total,
                             "duration_seconds": round(duration, 3) if duration is not None else None})
            sample_count = min(5, total) if total > 0 else 0
            indexes = sorted(set(int(i * (total - 1) / max(sample_count - 1, 1)) for i in range(sample_count)))
            for frame_idx in indexes:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok: continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                technical["sampled_frames"].append({"frame_index": frame_idx,
                    "timestamp_seconds": round(frame_idx / fps, 3) if fps > 0 else None,
                    "mean_brightness": round(float(gray.mean()), 2),
                    "contrast_stddev": round(float(gray.std()), 2),
                    "laplacian_variance_blur_indicator": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)})
            cap.release()
            if not technical["sampled_frames"]: warnings.append("No decodable video frames sampled.")
    else:
        warnings.append(f"Unsupported media type: {incident.get('input_type')}")

    detection_evidence = []
    for i, item in enumerate(detections, 1):
        detection_evidence.append({"evidence_id": f"{incident_id}-DET-{i:03d}", "index": i,
            "label": item.get("class_name") or item.get("label") or item.get("class") if isinstance(item, dict) else None,
            "confidence": item.get("confidence", item.get("score")) if isinstance(item, dict) else None,
            "bbox": item.get("bbox", item.get("box")) if isinstance(item, dict) else None,
            "raw_detection": item})

    package = {"agent": "Inspection / Vision Evidence Agent", "schema_version": "1.1",
        "incident_id": incident_id, "investigation_id": investigation_id,
        "incident_context": {k: incident.get(k) for k in ("inspection_id", "asset_id", "defect_type", "input_type", "source_filename", "detection_count", "confidence_threshold", "admin_decision")},
        "media": media, "technical_visual_analysis": technical,
        "detector_summary": {"defect_type": incident.get("defect_type"), "confidence": confidence_from_detections(incident.get("detections_json"))},
        "inspection_model_detections": detection_evidence,
        "assessment": {"original_media_available": media["original"]["available"],
                       "technical_decode_success": not any("could not" in x.lower() or "missing" in x.lower() for x in warnings),
                       "warnings": warnings,
                       "scope_note": "Technical image/frame quality and approved detector evidence only; no independent semantic defect confirmation or root-cause inference."},
        "summary": f"Evidence package contains {len(detection_evidence)} recorded detector result(s); {len(technical['sampled_frames'])} video frame(s) sampled.",
        "created_at_utc": datetime.now(timezone.utc).isoformat()}

    completed = datetime.now(timezone.utc)
    status = "completed" if media["original"]["available"] and not warnings else "completed_with_warnings"
    duration_ms = int((completed-started).total_seconds()*1000)
    with get_db_connection() as conn:
        conn.execute("""UPDATE investigation_agent_runs SET agent_status=?, input_json=?, output_json=?, evidence_refs_json=?, completed_at_utc=?, duration_ms=?, error_message=? WHERE agent_run_id=?""",
            ("completed", json.dumps({"incident_id": incident_id}, ensure_ascii=False), json.dumps(package, ensure_ascii=False),
             json.dumps([v for v in media.values() if v["available"]], ensure_ascii=False), completed.isoformat(), duration_ms,
             "; ".join(warnings) or None, agent_run_id))
        conn.execute("""UPDATE investigation_analysis SET investigation_findings=?, evidence_traceability_json=?, workflow_progress=20, active_agent='Knowledge Agent', investigation_status='running' WHERE investigation_id=?""",
            (package["summary"] + (" Warnings: " + "; ".join(warnings) if warnings else ""),
             json.dumps({"media":media,"detections":detection_evidence,"technical_visual_analysis":technical}, ensure_ascii=False), investigation_id))
    return package

def _json_load(value, default=None):
    if default is None:
        default = {}
    try:
        parsed = json.loads(value) if value else default
        return parsed
    except (TypeError, json.JSONDecodeError):
        return default


def execute_knowledge_and_reporting_agents(incident_id, investigation_id):
    """Run/persist KnowledgeAgent specialists and compile a traceable report.

    KnowledgeAgent remains a specialist library; this function owns orchestration
    and database persistence. The final report is a deterministic compilation,
    not an additional LLM call.
    """
    from app.agents.knowledge_agent import KnowledgeAgent

    started = datetime.now(timezone.utc)
    with get_db_connection() as conn:
        incident_row = conn.execute(
            "SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)
        ).fetchone()
        investigation_row = conn.execute(
            "SELECT * FROM investigation_analysis WHERE investigation_id=?",
            (investigation_id,),
        ).fetchone()
        if not incident_row or not investigation_row:
            raise ValueError("Incident/investigation record not found")
        run_rows = conn.execute(
            "SELECT * FROM investigation_agent_runs WHERE investigation_id=?",
            (investigation_id,),
        ).fetchall()
        runs_by_name = {r["agent_name"]: dict(r) for r in run_rows}
        evidence = _json_load(investigation_row["evidence_traceability_json"], {})

    incident = dict(incident_row)
    detections = _json_load(incident.get("detections_json"), [])
    video_summary = _json_load(incident.get("video_summary_json"), {})
    vision_output = {}
    vision_run = runs_by_name.get("Inspection / Vision Evidence Agent")
    if vision_run:
        vision_output = _json_load(vision_run.get("output_json"), {})

    # Pull available maintenance history records without assuming a fixed schema.
    maintenance_records = []
    with get_db_connection() as conn:
        table = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='maintenance_history'").fetchone()
        if table:
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(maintenance_history)").fetchall()}
            if columns:
                # Use known asset identifier only when the table actually has it.
                if "asset_id" in columns and incident.get("asset_id"):
                    maintenance_records = [dict(r) for r in conn.execute(
                        "SELECT * FROM maintenance_history WHERE asset_id=? LIMIT 100",
                        (incident["asset_id"],)).fetchall()]
                else:
                    maintenance_records = [dict(r) for r in conn.execute(
                        "SELECT * FROM maintenance_history LIMIT 100").fetchall()]

    # Normalize Vision Agent output into a compact evidence contract while
    # retaining the original package for full traceability.
    detector_summary = vision_output.get("detector_summary", {}) if isinstance(vision_output, dict) else {}
    vision_detections = vision_output.get("inspection_model_detections", []) if isinstance(vision_output, dict) else []
    if not isinstance(vision_detections, list):
        vision_detections = []
    vision_findings = {
        "defect_type": detector_summary.get("defect_type") or incident.get("defect_type"),
        "detector_confidence": detector_summary.get("confidence"),
        "findings": [{"evidence_id": d.get("evidence_id"), "label": d.get("label"),
             "confidence": d.get("confidence"), "bbox": d.get("bbox"),
             "raw_detection": d.get("raw_detection")}
             for d in vision_detections if isinstance(d, dict)],
        "source": "Inspection / Vision Evidence Agent",
        "evidence_traceability": evidence,
    }

    context = {
        "incident_id": incident_id,
        "investigation_id": investigation_id,
        "incident": {k: incident.get(k) for k in (
            "asset_id", "defect_type", "input_type", "source_filename",
            "detection_count", "confidence_threshold", "admin_decision",
        )},
        "inspection_detections": detections,
        "video_summary": video_summary,
        "approved_visual_evidence_package": vision_output,
        "vision_findings": vision_findings,
        "evidence_traceability": evidence,
        "maintenance_history_records": maintenance_records,
        "maintenance_history_data_origin": "database records; inspect each record's data_origin where present",
        "knowledge_base_documents": [],
        "equipment_manual_excerpts": [],
        "troubleshooting_guide_excerpts": [],
        "limitations": [
            "No document retrieval adapter is wired in this app.py; manual/guide excerpts are empty unless supplied by a future retrieval layer.",
            "Do not infer root cause from detector confidence alone.",
        ],
    }

    # Mark Knowledge Agent parent run as running.
    knowledge_run = runs_by_name.get("Knowledge Agent")
    if knowledge_run:
        with get_db_connection() as conn:
            conn.execute("UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, error_message=NULL WHERE agent_run_id=?",
                         (started.isoformat(), knowledge_run["agent_run_id"]))
            conn.execute("UPDATE investigation_analysis SET active_agent='Knowledge Agent', investigation_status='knowledge_retrieval', workflow_progress=25 WHERE investigation_id=?",
                         (investigation_id,))

    specialist_mapping = {
        "root_cause": ("Root Cause Agent", "root_cause"),
        "maintenance_history": ("Maintenance History Agent", "maintenance_history"),
        "troubleshooting_guide": ("Troubleshooting Guide Agent", "troubleshooting_guide"),
        "equipment_manual": ("Equipment Manual Agent", "equipment_manual"),
    }
    outputs = {}
    knowledge = KnowledgeAgent()
    for key, specialist in knowledge.specialists().items():
        display_name, context_key = specialist_mapping[key]
        run = runs_by_name.get(display_name)
        if not run:
            continue
        run_started = datetime.now(timezone.utc)
        with get_db_connection() as conn:
            conn.execute("UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, error_message=NULL, input_json=? WHERE agent_run_id=?",
                         (run_started.isoformat(), json.dumps(context, ensure_ascii=False, default=str), run["agent_run_id"]))
            conn.execute("UPDATE investigation_analysis SET active_agent=?, investigation_status='knowledge_synthesis', workflow_progress=? WHERE investigation_id=?",
                         (display_name, 30 + list(specialist_mapping).index(key)*12, investigation_id))
        try:
            result = specialist.invoke(context, raise_on_error=False)
            if not isinstance(result, dict):
                raise TypeError(f"{display_name} returned a non-dictionary result")
        except Exception as exc:
            completed = datetime.now(timezone.utc)
            result = {"investigation_id": investigation_id, "incident_id": incident_id,
                "agent_key": key, "agent_name": display_name, "execution_status": "failed",
                "started_at": run_started.isoformat(), "completed_at": completed.isoformat(),
                "response": None, "error": {"type": type(exc).__name__, "message": str(exc)}}
        completed = datetime.now(timezone.utc)
        status = "completed" if result.get("execution_status") == "completed" else "failed"
        outputs[key] = result
        # Commit each specialist envelope into Westlake.db before the next LLM call.
        with get_db_connection() as conn:
            conn.execute("""UPDATE investigation_agent_runs
                SET agent_status=?, output_json=?, completed_at_utc=?, duration_ms=?, error_message=?
                WHERE agent_run_id=?""",
                (status, json.dumps(result, ensure_ascii=False, default=str),
                 completed.isoformat(), int((completed-run_started).total_seconds()*1000),
                 (result.get("error") or {}).get("message") if status == "failed" else None,
                 run["agent_run_id"]))

    knowledge_completed = datetime.now(timezone.utc)
    knowledge_envelope = {
        "agent_name": "Knowledge Agent",
        "execution_status": "completed" if outputs and len(outputs) == len(specialist_mapping) and all(x.get("execution_status") == "completed" for x in outputs.values()) else "completed_with_errors",
        "specialist_results": outputs,
        "context_scope": {"maintenance_records_count": len(maintenance_records), "manual_excerpts_count": 0, "guide_excerpts_count": 0},
    }
    if knowledge_run:
        with get_db_connection() as conn:
            conn.execute("""UPDATE investigation_agent_runs SET agent_status=?, output_json=?, completed_at_utc=?, duration_ms=?, error_message=? WHERE agent_run_id=?""",
                         ("completed" if knowledge_envelope["execution_status"] == "completed" else "failed",
                          json.dumps(knowledge_envelope, ensure_ascii=False, default=str), knowledge_completed.isoformat(),
                          int((knowledge_completed-started).total_seconds()*1000),
                          None if knowledge_envelope["execution_status"] == "completed" else "One or more specialist calls failed",
                          knowledge_run["agent_run_id"]))

    report = {
        "report_type": "compiled_investigation_summary",
        "report_generation_method": "deterministic compilation; no separate reporting LLM invoked",
        "incident": context["incident"],
        "vision_evidence": vision_output,
        "knowledge_specialists": outputs,
        "maintenance_history_record_count": len(maintenance_records),
        "limitations": context["limitations"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    reporting_run = runs_by_name.get("Investigation Reporting Agent")
    report_started = datetime.now(timezone.utc)
    if reporting_run:
        with get_db_connection() as conn:
            conn.execute("UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=? WHERE agent_run_id=?",
                         (report_started.isoformat(), reporting_run["agent_run_id"]))
            conn.execute("UPDATE investigation_analysis SET active_agent='Investigation Reporting Agent', investigation_status='report_generation', workflow_progress=90 WHERE investigation_id=?",
                         (investigation_id,))
            conn.execute("""UPDATE investigation_agent_runs SET agent_status='completed', output_json=?, completed_at_utc=?, duration_ms=? WHERE agent_run_id=?""",
                         (json.dumps(report, ensure_ascii=False, default=str), datetime.now(timezone.utc).isoformat(),
                          int((datetime.now(timezone.utc)-report_started).total_seconds()*1000), reporting_run["agent_run_id"]))
    final_status = "pending_human_review"
    with get_db_connection() as conn:
        conn.execute("""UPDATE investigation_analysis SET report_json=?, investigation_findings=?, investigation_status=?, active_agent=NULL, workflow_progress=100, completed_at_utc=? WHERE investigation_id=?""",
                     (json.dumps(report, ensure_ascii=False, default=str),
                      "Specialist investigation compiled. Review individual outputs and evidence limitations.",
                      final_status, datetime.now(timezone.utc).isoformat(), investigation_id))
        conn.execute("UPDATE incident_repository SET investigation_status=? WHERE incident_id=?",
                     (final_status, incident_id))
    return report


def execute_investigation_workflow(incident_id, investigation_id):
    """Execute Vision Evidence -> Knowledge specialists -> compiled report."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT agent_run_id FROM investigation_agent_runs WHERE investigation_id=? AND agent_name=?",
                           (investigation_id, "Inspection / Vision Evidence Agent")).fetchone()
    if not row:
        raise RuntimeError("Vision Evidence Agent run row is missing")
    execute_vision_evidence_agent(incident_id, investigation_id, row["agent_run_id"])
    return execute_knowledge_and_reporting_agents(incident_id, investigation_id)


def enqueue_investigation_for_incident(incident_id, approved_by):
    """Idempotently create an investigation and its 7 agent-run rows after Admin approval."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        incident = conn.execute("SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)).fetchone()
        if not incident:
            raise ValueError("Incident not found")
        existing = conn.execute("SELECT investigation_id FROM investigation_analysis WHERE incident_id=? ORDER BY revision_no DESC LIMIT 1", (incident_id,)).fetchone()
        if existing:
            return existing["investigation_id"], False
        investigation_id = "INV-" + uuid.uuid4().hex[:12].upper()
        conn.execute("""INSERT INTO investigation_analysis
            (investigation_id, incident_id, revision_no, investigation_status, active_agent,
             workflow_progress, defect_summary, created_at_utc)
            VALUES (?, ?, 1, 'queued', 'Investigation Orchestration Agent', 0, ?, ?)""",
            (investigation_id, incident_id, incident["defect_type"], now))
        for agent_name in INVESTIGATION_AGENT_NAMES:
            conn.execute("""INSERT INTO investigation_agent_runs
                (agent_run_id, investigation_id, agent_name, agent_status, input_json)
                VALUES (?, ?, ?, 'queued', ?)""",
                ("RUN-" + uuid.uuid4().hex[:12].upper(), investigation_id, agent_name,
                 json.dumps({"incident_id": incident_id, "approved_by": approved_by})))
        conn.execute("UPDATE incident_repository SET investigation_status='queued' WHERE incident_id=?", (incident_id,))
    return investigation_id, True


def allowed_file(filename, extensions):
    return bool(filename) and "." in filename and filename.rsplit(".", 1)[1].lower() in extensions


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def render_inspection_page(**kwargs):
    return render_template(
        "visual_inspection.html",
        username=session.get("username"),
        role=session.get("role"),
        **kwargs,
    )



def summarize_detection_outputs(detections):
    """Return most frequent detector label and maximum confidence."""
    if not isinstance(detections, list):
        detections = []
    valid = [d for d in detections if isinstance(d, dict)]
    labels = [str(d.get("label") or d.get("class_name") or d.get("class") or "").strip() for d in valid]
    labels = [x for x in labels if x]
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    defect_type = max(counts, key=lambda x: (counts[x], -labels.index(x))) if counts else "Unknown"
    scores = []
    for d in valid:
        try:
            raw = d.get("confidence", d.get("score"))
            if raw is not None: scores.append(float(raw))
        except (TypeError, ValueError): pass
    return defect_type, max(scores) if scores else None

def create_incident_record(
    *,
    inspection_id,
    input_type,
    original_filename,
    source_path,
    annotated_path,
    confidence,
    result,
    incident_id=None,
):
    """Persist metadata for evidence already stored under static/inspection_results/incident."""
    detection_count = (
        int(result.get("count", 0))
        if input_type == "image"
        else int(result.get("detection_count", 0))
    )
    if detection_count <= 0:
        return None

    timestamp = datetime.now(timezone.utc)
    incident_id = incident_id or (
        f"INC-{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8].upper()}"
    )
    original_copy = Path(source_path)
    annotated_copy = Path(annotated_path)
    if not original_copy.is_file():
        raise FileNotFoundError(f"Original evidence file not found: {original_copy}")
    if not annotated_copy.is_file():
        raise FileNotFoundError(f"Annotated evidence file not found: {annotated_copy}")

    metadata = {
        "schema_version": "1.0",
        "incident_id": incident_id,
        "inspection_id": inspection_id,
        "created_at_utc": timestamp.isoformat(),
        "incident_type": "visual_defect",
        "defect_type": summarize_detection_outputs(result.get("detections", []))[0],
        "input_type": input_type,
        "source_filename": original_filename,
        "confidence_threshold": float(confidence),
        "detection_count": detection_count,
        "model_confidence": summarize_detection_outputs(result.get("detections", []))[1],
        "inspection_status": "pending_review",
        "investigation_status": "not_started",
        "evidence": {
            "original_media": str(original_copy.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "annotated_media": str(annotated_copy.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
        "detections": result.get("detections", []) if input_type == "image" else [],
        "video_summary": (
            {
                "total_frames": result.get("total_frames", 0),
                "frames_with_cracks": result.get("frames_with_cracks", 0),
                "frame_detections": result.get("frame_detections", []),
            }
            if input_type == "video"
            else None
        ),
        "created_by": session.get("username"),
    }

    # SQLite is the authoritative incident metadata store; no metadata.json sidecar.
    insert_incident_db(metadata)
    return metadata


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        role = request.form.get("role", "")
        password = request.form.get("password", "")
        if username and role in ROLE_PASSWORDS and password == ROLE_PASSWORDS[role]:
            session.clear()
            session["username"] = username
            session["role"] = role
            return redirect(url_for("dashboard"))
        flash("Invalid username, account type, or password. Please try again.", "error")
    return render_template("login.html")


@app.route("/dashboard")
@login_required
def dashboard():
    with get_db_connection() as conn:
        total_incidents = conn.execute(
            "SELECT COUNT(*) FROM incident_repository"
        ).fetchone()[0]
        total_detections = conn.execute(
            "SELECT COALESCE(SUM(detection_count), 0) FROM incident_repository"
        ).fetchone()[0]
        pending_reviews = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status = 'pending_review'
        """).fetchone()[0]
        approved_incidents = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('approved', 'finalized')
        """).fetchone()[0]
        revision_incidents = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('revision_required', 'operator_revision_required')
        """).fetchone()[0]
        recent_rows = conn.execute("""
            SELECT incident_id, asset_id, input_type, defect_type,
                   detection_count, created_at_utc, inspection_status,
                   investigation_status, source_filename
            FROM incident_repository
            ORDER BY created_at_utc DESC
            LIMIT 8
        """).fetchall()
        priority_rows = conn.execute("""
            SELECT incident_id, asset_id, defect_type, detection_count,
                   created_at_utc, investigation_status, inspection_status
            FROM incident_repository
            WHERE detection_count > 0
              AND inspection_status NOT IN ('approved', 'finalized')
            ORDER BY detection_count DESC, created_at_utc DESC
            LIMIT 5
        """).fetchall()

    recent_inspections = [dict(row) for row in recent_rows]
    priority_findings = [dict(row) for row in priority_rows]
    return render_template(
        "dashboard.html",
        username=session["username"],
        role=session["role"],
        total_inspections=total_incidents,
        abnormalities_detected=total_detections,
        ai_investigations=pending_reviews,
        maintenance_actions=revision_incidents,
        approved_incidents=approved_incidents,
        pending_reviews=pending_reviews,
        recent_inspections=recent_inspections,
        priority_findings=priority_findings,
    )




@app.route("/inspections")
@login_required
def all_inspections():
    """List all stored inspection records with links to their evidence."""
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT incident_id, asset_id, input_type, defect_type, detection_count,
                   created_at_utc, inspection_status, investigation_status, source_filename
            FROM incident_repository
            ORDER BY created_at_utc DESC
        """).fetchall()
    return render_template(
        "inspections.html", username=session.get("username"),
        role=session.get("role"), inspections=[dict(row) for row in rows]
    )


@app.route("/inspection/<incident_id>")
@login_required
def inspection_details(incident_id):
    """Display original and annotated evidence for an incident to authenticated users."""
    # Strictly constrain IDs before using them to resolve any filesystem paths.
    if not re.fullmatch(r"INC-[A-Za-z0-9T]+-[A-Fa-f0-9]+", incident_id):
        flash("Invalid inspection reference.", "error")
        return redirect(url_for("dashboard"))

    row = get_incident_row(incident_id)
    if row is None:
        flash("Inspection record was not found in Westlake.db.", "warning")
        return redirect(url_for("dashboard"))

    item = dict(row)
    static_root = (PROJECT_ROOT / "static").resolve()

    def safe_media_url(stored_path):
        """Return a static URL only for an existing file contained under static/."""
        if not stored_path:
            return None
        raw = Path(str(stored_path))
        # Database paths are expected to be project-relative, e.g. static/... .
        candidate = raw if raw.is_absolute() else (PROJECT_ROOT / raw)
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(static_root)
        except (OSError, RuntimeError, ValueError):
            return None
        if not resolved.is_file():
            return None
        relative_to_static = resolved.relative_to(static_root).as_posix()
        return url_for("static", filename=relative_to_static)

    item["original_url"] = safe_media_url(item.get("original_media_path"))
    item["annotated_url"] = safe_media_url(item.get("annotated_media_path"))
    try:
        item["detections"] = json.loads(item.get("detections_json") or "[]")
    except (TypeError, json.JSONDecodeError):
        item["detections"] = []
    try:
        item["video_summary"] = json.loads(item.get("video_summary_json")) if item.get("video_summary_json") else None
    except (TypeError, json.JSONDecodeError):
        item["video_summary"] = None

    return render_template(
        "inspection_details.html",
        username=session.get("username"),
        role=session.get("role"),
        item=item,
    )


@app.route("/asset-portfolio")
@login_required
def asset_portfolio():
    if session.get("role") != "admin":
        flash("Asset Portfolio is accessible to Admin accounts only.", "warning")
        return redirect(url_for("dashboard"))
    return "Asset Portfolio module is under development."


@app.route("/visual-inspection", methods=["GET", "POST"])
@login_required
def visual_inspection():
    if request.method == "GET":
        return render_inspection_page()

    # Handle the Human-in-the-Loop submission before validating an upload.
    # Review POSTs contain decision fields, not a new inspection_file.
    if request.form.get("review_action") == "submit_human_review":
        incident_id = request.form.get("incident_id", "").strip()
        decision = request.form.get("user_decision", "").strip().upper()
        corrected_label = request.form.get("corrected_label", "").strip()
        reason = request.form.get("user_reason", "").strip()

        if not incident_id or not re.fullmatch(r"INC-[A-Za-z0-9T]+-[A-F0-9]+", incident_id):
            flash("Invalid incident reference. Please reopen the inspection result and try again.", "error")
            return redirect(url_for("visual_inspection"))

        if decision not in {"ACCEPT", "OVERRIDE", "REJECT"}:
            flash("Select Accept, Override, or Reject before submitting.", "error")
            return redirect(url_for("visual_inspection"))

        if decision == "OVERRIDE" and not corrected_label:
            flash("Enter the corrected defect classification for Override.", "error")
            return redirect(url_for("visual_inspection"))

        if decision in {"OVERRIDE", "REJECT"} and not reason:
            flash("Reasoning is required for Override and Reject.", "error")
            return redirect(url_for("visual_inspection"))

        row = get_incident_row(incident_id)
        if row is None:
            flash("Incident was not found in Westlake.db. Please run the inspection again.", "error")
            return redirect(url_for("visual_inspection"))

        if row["inspection_status"] not in {"pending_review", "revision_required", "operator_revision_required"}:
            flash("This incident is no longer awaiting operator review.", "warning")
            return redirect(url_for("visual_inspection"))

        submitted_at = datetime.now(timezone.utc).isoformat()
        operator_payload = {
            "decision": decision,
            "corrected_label": corrected_label if decision == "OVERRIDE" else None,
            "reason": reason,
            "submitted_by": session.get("username"),
            "submitted_at": submitted_at,
        }
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE incident_repository
                SET operator_decision = ?,
                    operator_reviewed_by = ?,
                    operator_submitted_at_utc = ?,
                    operator_review_comments = ?,
                    inspection_status = 'pending_review'
                WHERE incident_id = ?
            """, (
                decision, session.get("username"), submitted_at,
                reason, incident_id
            ))

        flash(f"Incident {incident_id} submitted successfully for Administrator review.", "success")
        return redirect(url_for("visual_inspection"))

    uploaded_file = request.files.get("inspection_file")
    input_type = request.form.get("input_type", "image").strip().lower()
    if input_type not in {"image", "video"}:
        flash("Invalid inspection input type.", "error")
        return redirect(url_for("visual_inspection"))

    # HTML slider posts 5..95 percent; YOLO expects 0.05..0.95.
    try:
        confidence_percent = float(request.form.get("confidence", 5))
    except (TypeError, ValueError):
        confidence_percent = 5.0
    confidence_percent = max(5.0, min(confidence_percent, 95.0))
    confidence = confidence_percent / 100.0

    if not uploaded_file or not uploaded_file.filename:
        flash("Please upload an image or video.", "error")
        return redirect(url_for("visual_inspection"))

    original_filename = secure_filename(uploaded_file.filename)
    extensions = IMAGE_EXTENSIONS if input_type == "image" else VIDEO_EXTENSIONS
    if not allowed_file(original_filename, extensions):
        flash("Unsupported file format for the selected inspection type.", "error")
        return redirect(url_for("visual_inspection"))

    inspection_id = uuid.uuid4().hex
    incident_id = (
        f"INC-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:8].upper()}"
    )
    incident_evidence_dir = INCIDENT_DIR / incident_id
    original_dir = incident_evidence_dir / "original"
    annotated_dir = incident_evidence_dir / "annotated"
    original_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir.mkdir(parents=True, exist_ok=False)

    extension = original_filename.rsplit(".",  1)[1].lower()
    input_path = original_dir / f"original.{extension}"
    uploaded_file.save(input_path)

    output_extension = "jpg" if input_type == "image" else "mp4"
    output_path = annotated_dir / f"annotated.{output_extension}"

    try:
        result = (
            inspect_image(input_path, output_path, confidence)
            if input_type == "image"
            else inspect_video(input_path, output_path, confidence)
        )

        incident = create_incident_record(
            inspection_id=inspection_id,
            input_type=input_type,
            original_filename=original_filename,
            source_path=input_path,
            annotated_path=output_path,
            confidence=confidence,
            result=result,
            incident_id=incident_id,
        )

        annotated_url = url_for(
            "static",
            filename=output_path.relative_to(PROJECT_ROOT / "static").as_posix(),
        )
        return render_inspection_page(
            result=result,
            input_type=input_type,
            annotated_url=annotated_url,
            original_filename=original_filename,
            confidence=confidence,
            incident_created=incident is not None,
            incident=incident,
        )
    except Exception as exc:
        app.logger.exception("Visual inspection failed")
        flash(f"Inspection failed: {exc}", "error")
        return redirect(url_for("visual_inspection"))




def is_admin():
    return session.get("role", "").lower() in {"admin", "administrator"}


def confidence_from_detections(detections_json):
    try:
        detections = json.loads(detections_json or "[]")
    except (TypeError, json.JSONDecodeError):
        detections = []
    values = []
    for detection in detections if isinstance(detections, list) else []:
        if not isinstance(detection, dict):
            continue
        raw = detection.get("confidence", detection.get("score"))
        try:
            if raw is not None:
                values.append(float(raw))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def row_to_admin_assessment(row):
    return {
        "incident_id": row["incident_id"],
        "asset_id": row["asset_id"] or "—",
        "model_label": (row["defect_type"] or "unknown").title(),
        "model_confidence": confidence_from_detections(row["detections_json"]),
        "operator_decision": row["operator_decision"] or "Not submitted",
        "operator": row["operator_reviewed_by"] or "—",
        "submitted_at": row["operator_submitted_at_utc"] or row["created_at_utc"] or "—",
        "status": row["inspection_status"],
    }


def get_incident_row(incident_id):
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT * FROM incident_repository WHERE incident_id = ?",
            (incident_id,)
        ).fetchone()


@app.route("/admin-portal")
@login_required
def admin_portal():
    if not is_admin():
        flash("Administrator Portal is accessible to Admin accounts only.", "warning")
        return redirect(url_for("dashboard"))

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM incident_repository
            WHERE inspection_status IN ('pending_review', 'approved', 'revision_required')
            ORDER BY COALESCE(operator_submitted_at_utc, created_at_utc) DESC
        """).fetchall()
        pending_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status = 'pending_review'
        """).fetchone()[0]
        approved_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('approved', 'finalized')
        """).fetchone()[0]
        revision_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('revision_required', 'operator_revision_required')
        """).fetchone()[0]

    assessments = [row_to_admin_assessment(row) for row in rows]
    return render_template(
        "admin_portal.html",
        username=session.get("username"),
        role=session.get("role"),
        assessments=assessments,
        pending_count=pending_count,
        approved_count=approved_count,
        revision_count=revision_count,
    )


@app.route("/admin-review/<incident_id>", methods=["GET", "POST"])
@login_required
def admin_review_assessment(incident_id):
    if not is_admin():
        flash("Assessment review is restricted to Admin accounts.", "warning")
        return redirect(url_for("dashboard"))

    row = get_incident_row(incident_id)
    if row is None:
        flash("Incident assessment was not found in Westlake.db.", "error")
        return redirect(url_for("admin_portal"))

    item = dict(row)
    item["detections"] = json.loads(item.get("detections_json") or "[]")
    item["video_summary"] = (
        json.loads(item["video_summary_json"])
        if item.get("video_summary_json") else None
    )
    item["evidence"] = {
        "original_media": item.get("original_media_path"),
        "annotated_media": item.get("annotated_media_path"),
    }

    if request.method == "POST":
        decision = request.form.get("admin_decision", "").strip().lower()
        comments = request.form.get("admin_comments", "").strip()
        if decision not in {"approve", "decline"}:
            flash("Choose Approve or Return for Revision.", "error")
            return redirect(url_for("admin_review_assessment", incident_id=incident_id))
        if decision == "decline" and not comments:
            flash("Comments are required when returning an assessment for revision.", "error")
            return redirect(url_for("admin_review_assessment", incident_id=incident_id))

        now = datetime.now(timezone.utc).isoformat()
        new_status = "approved" if decision == "approve" else "revision_required"
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE incident_repository
                SET inspection_status = ?,
                    admin_decision = ?,
                    admin_reviewed_by = ?,
                    admin_reviewed_at_utc = ?,
                    admin_review_comments = ?
                WHERE incident_id = ?
            """, (
                new_status, decision.upper(), session.get("username"),
                now, comments, incident_id
            ))
        if decision == "approve":
            try:
                investigation_id, created = enqueue_investigation_for_incident(
                    incident_id, session.get("username")
                )
                if created:
                    execute_investigation_workflow(incident_id, investigation_id)
                else:
                    # Idempotent approval: do not duplicate rows; resume only if queued/running.
                    with get_db_connection() as conn:
                        state = conn.execute("SELECT investigation_status FROM investigation_analysis WHERE investigation_id=?",
                                             (investigation_id,)).fetchone()
                    if state and state["investigation_status"] in {"queued", "running", "vision_analysis", "knowledge_retrieval", "knowledge_synthesis", "report_generation"}:
                        execute_investigation_workflow(incident_id, investigation_id)
            except Exception:
                app.logger.exception("Could not queue/run initial investigation for %s", incident_id)
                flash("Assessment approved, but investigation initialization encountered an error. Check server logs.", "warning")

        flash(
            "Assessment approved and finalized."
            if decision == "approve"
            else "Assessment returned to operator for revision.",
            "success",
        )
        return redirect(url_for("admin_portal"))

    original_path = item.get("original_media_path") or ""
    annotated_path = item.get("annotated_media_path") or ""
    original_url = (
        url_for("static", filename=original_path.replace("static/", "", 1))
        if original_path.startswith("static/") else None
    )
    annotated_url = (
        url_for("static", filename=annotated_path.replace("static/", "", 1))
        if annotated_path.startswith("static/") else None
    )

    return render_template_string("""
    <!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>MAIP | Assessment Review</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/dashboard.css') }}">
    <style>
      .review-wrap{max-width:1100px;margin:36px auto;padding:0 24px}
      .review-card{background:#fff;border:1px solid #e7e9ed;border-radius:12px;padding:24px;margin:20px 0}
      .evidence-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
      .evidence-grid img,.evidence-grid video{width:100%;max-height:480px;object-fit:contain;background:#111;border-radius:8px}
      label{display:block;font-weight:600;margin:14px 0 8px}
      textarea{width:100%;min-height:110px;padding:12px;border:1px solid #dfe2e7;border-radius:8px}
      .decision-buttons{display:flex;gap:12px;margin-top:16px;flex-wrap:wrap}
      .decision-buttons button{padding:12px 20px;border:0;border-radius:7px;cursor:pointer;font-weight:600}
      .approve{background:#247448;color:white}.decline{background:#d92d2d;color:white}
      @media(max-width:760px){.evidence-grid{grid-template-columns:1fr}}
    </style></head><body class="dashboard-page">
    <main class="review-wrap">
      <a href="{{ url_for('admin_portal') }}">← Back to Administrator Portal</a>
      <h1>Assessment Review</h1><p>Incident: <strong>{{ item.incident_id }}</strong></p>
      <section class="review-card"><h3>Incident details</h3>
        <p><b>Asset:</b> {{ item.asset_id or '—' }}</p>
        <p><b>Defect:</b> {{ item.defect_type|default('Crack')|title }}</p>
        <p><b>Detection count:</b> {{ item.detection_count|default(0) }}</p>
        <p><b>Threshold:</b> {{ item.confidence_threshold|default('—') }}</p>
        <p><b>Operator:</b> {{ item.operator_reviewed_by or '—' }}</p>
        <p><b>Operator decision:</b> {{ item.operator_decision or '—' }}</p>
        <p><b>Operator comments:</b> {{ item.operator_review_comments or '—' }}</p>
        <p><b>Current workflow status:</b> {{ item.inspection_status|replace('_',' ')|title }}</p>
      </section>
      <section class="review-card"><h3>Evidence</h3><div class="evidence-grid">
        <div><h4>Original media</h4>
          {% if original_url %}{% if item.input_type == 'video' %}<video controls src="{{ original_url }}"></video>{% else %}<img src="{{ original_url }}" alt="Original evidence">{% endif %}{% else %}<p>Evidence path unavailable for web preview.</p>{% endif %}
        </div>
        <div><h4>Annotated model output</h4>
          {% if annotated_url %}{% if item.input_type == 'video' %}<video controls src="{{ annotated_url }}"></video>{% else %}<img src="{{ annotated_url }}" alt="Annotated model output">{% endif %}{% else %}<p>Annotated evidence unavailable for web preview.</p>{% endif %}
        </div>
      </div></section>
      <section class="review-card"><h3>Administrator decision</h3>
        <form method="post">
          <label for="admin_comments">Review comments (required for return)</label>
          <textarea id="admin_comments" name="admin_comments" placeholder="Document rationale or requested operator corrections"></textarea>
          <div class="decision-buttons">
            <button class="approve" type="submit" name="admin_decision" value="approve">Approve &amp; Finalize</button>
            <button class="decline" type="submit" name="admin_decision" value="decline">Return for Revision</button>
          </div>
        </form>
      </section>
    </main></body></html>
    """, item=item, original_url=original_url, annotated_url=annotated_url)


@app.route("/ai-investigation")
@login_required
def ai_investigation():
    with get_db_connection() as conn:
        rows = conn.execute("""SELECT ia.*, ir.asset_id, ir.defect_type, ir.detection_count, ir.detections_json,
                    ir.created_at_utc AS incident_created_at
            FROM investigation_analysis ia
            JOIN incident_repository ir ON ir.incident_id=ia.incident_id
            ORDER BY ia.created_at_utc DESC""").fetchall()
        investigations = []
        for row in rows:
            item = dict(row)
            item["model_confidence"] = confidence_from_detections(item.get("detections_json"))
            item["agent_runs"] = [dict(x) for x in conn.execute(
                "SELECT * FROM investigation_agent_runs WHERE investigation_id=? ORDER BY rowid",
                (item["investigation_id"],)).fetchall()]
            try:
                item["report"] = json.loads(item.get("report_json") or "{}")
            except json.JSONDecodeError:
                item["report"] = {}
            investigations.append(item)
    summary = {
        "total": len(investigations),
        "running": sum(x["investigation_status"] in {"running", "vision_analysis", "knowledge_retrieval", "knowledge_synthesis", "report_generation"} for x in investigations),
        "review": sum(x["investigation_status"] == "pending_human_review" for x in investigations),
        "decided": sum(x["investigation_status"] in {"accepted", "overridden", "rejected"} for x in investigations),
    }
    return render_template("ai_investigation.html", investigations=investigations,
                          summary=summary, username=session.get("username"), role=session.get("role"))


@app.route("/api/investigation/<investigation_id>/status")
@login_required
def investigation_status_api(investigation_id):
    """Return authoritative investigation + specialist state from Westlake.db."""
    with get_db_connection() as conn:
        investigation = conn.execute(
            """SELECT investigation_id, incident_id, investigation_status,
                      active_agent, workflow_progress, report_json, completed_at_utc
               FROM investigation_analysis WHERE investigation_id=?""",
            (investigation_id,)
        ).fetchone()
        if not investigation:
            return jsonify({"error": "Investigation not found"}), 404
        runs = conn.execute(
            """SELECT agent_run_id, agent_name, agent_status, started_at_utc,
                      completed_at_utc, duration_ms, error_message, output_json
               FROM investigation_agent_runs
               WHERE investigation_id=? ORDER BY rowid""",
            (investigation_id,)
        ).fetchall()
    parsed_runs = []
    for row in runs:
        item = dict(row)
        raw = item.pop("output_json", None)
        try: item["output"] = json.loads(raw or "{}")
        except (TypeError, json.JSONDecodeError): item["output"] = {}
        parsed_runs.append(item)
    item = dict(investigation)
    raw_report = item.pop("report_json", None)
    try: item["report"] = json.loads(raw_report or "{}")
    except (TypeError, json.JSONDecodeError): item["report"] = {}
    return jsonify({"investigation": item, "agent_runs": parsed_runs})


@app.route("/maintenance-actions")
@login_required
def maintenance_actions():
    return "Maintenance Actions module is under development."


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
