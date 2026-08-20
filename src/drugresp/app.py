"""Drug Explorer HTTP app. Reads results/bundle/ only. No modelling."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from drugresp.config import load_config

STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"
ALLOWED_SORTS = {
    "lift_ci_lower",
    "lift_2sridge_over_lineage",
    "spearman_two_stage_ridge",
    "spearman_lineage_only",
    "reproducibility_adjusted_score",
    "drug_name",
    "n_cell_lines",
    "target_pathway",
}


def _bundle_dir() -> Path:
    cfg = load_config()
    path = Path(cfg["paths"]["results"]) / "bundle"
    if not path.is_dir():
        raise RuntimeError(f"Results bundle is missing: {path}")
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _drugs() -> list[dict[str, Any]]:
    return _read_json(_bundle_dir() / "drugs.json")


@lru_cache(maxsize=1)
def _summary() -> dict[str, Any]:
    return _read_json(_bundle_dir() / "summary.json")


@lru_cache(maxsize=1)
def _drugs_by_id() -> dict[int, dict[str, Any]]:
    return {int(d["drug_id"]): d for d in _drugs()}


def _sklearn_imported() -> bool:
    return any(name == "sklearn" or name.startswith("sklearn.") for name in sys.modules)


def create_app() -> FastAPI:
    application = FastAPI(
        title="Drug Explorer",
        docs_url=None,
        redoc_url=None,
    )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        bundle = _bundle_dir()
        files = [p for p in bundle.rglob("*") if p.is_file()]
        return {
            "ok": True,
            "trained": False,
            "modelling": False,
            "sklearn_imported": _sklearn_imported(),
            "bundle": bundle.as_posix(),
            "n_files": len(files),
            "n_drugs": len(_drugs()),
            "size_bytes": sum(p.stat().st_size for p in files),
        }

    @application.get("/api/summary")
    def summary() -> dict[str, Any]:
        return _summary()

    @application.get("/api/drugs")
    def list_drugs(
        q: str | None = None,
        pathway: str | None = None,
        sort: str = Query(default="lift_ci_lower"),
        order: str = Query(default="desc"),
    ) -> dict[str, Any]:
        if sort not in ALLOWED_SORTS:
            raise HTTPException(status_code=400, detail=f"Unknown sort field {sort}")
        descending = order.lower() != "asc"
        rows = list(_drugs())
        if pathway:
            rows = [d for d in rows if (d.get("target_pathway") or "") == pathway]
        if q:
            needle = q.strip().lower()
            rows = [
                d
                for d in rows
                if needle in str(d.get("drug_name") or "").lower()
                or needle in str(d.get("drug_id"))
                or needle in str(d.get("target_pathway") or "").lower()
            ]

        def sort_key(rec: dict[str, Any]) -> tuple:
            value = rec.get(sort)
            missing = value is None
            if sort == "drug_name" or sort == "target_pathway":
                text = str(value or "")
                return (missing, text.lower() if not descending else text.lower())
            number = float(value) if value is not None else 0.0
            return (missing, -number if descending else number)

        if sort == "reproducibility_adjusted_score":
            with_ref = [d for d in rows if d.get("reference_available")]
            without = [d for d in rows if not d.get("reference_available")]
            with_ref.sort(key=sort_key)
            without.sort(
                key=lambda d: (
                    d.get("lift_ci_lower") is None,
                    -(d.get("lift_ci_lower") or 0.0),
                    int(d["drug_id"]),
                )
            )
            rows = with_ref + without
        else:
            rows.sort(key=sort_key)

        return {
            "n": len(rows),
            "n_panel": len(_drugs()),
            "sort": sort,
            "order": "desc" if descending else "asc",
            "default_sort": (_summary().get("default_sort") or {"field": "lift_ci_lower", "order": "descending"}),
            "thesis": _summary().get("thesis"),
            "drugs": rows,
        }

    @application.get("/api/drugs/{drug_id}")
    def drug_detail(drug_id: int) -> dict[str, Any]:
        rec = _drugs_by_id().get(int(drug_id))
        if rec is None:
            raise HTTPException(status_code=404, detail="Drug not in the included panel")
        bundle = _bundle_dir()
        scatter_path = bundle / f"drug_{int(drug_id)}_scatter.json"
        feature_path = bundle / f"drug_{int(drug_id)}_features.json"
        if not scatter_path.is_file() or not feature_path.is_file():
            raise HTTPException(status_code=404, detail="Cached drug files are missing")
        payload = dict(rec)
        payload["scatter"] = _read_json(scatter_path)
        payload["features"] = _read_json(feature_path)
        return payload

    @application.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @application.get("/app.js")
    def app_js() -> FileResponse:
        return FileResponse(STATIC_DIR / "app.js", media_type="text/javascript")

    @application.get("/styles.css")
    def styles() -> FileResponse:
        return FileResponse(STATIC_DIR / "styles.css", media_type="text/css")

    application.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return application


app = create_app()


def serve_app(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, reload=False)
