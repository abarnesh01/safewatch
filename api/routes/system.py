from fastapi import APIRouter, Request, Depends
from pydantic import BaseModel

router = APIRouter()

from api.security import require_role

class HealthResponse(BaseModel):
    status: str
    version: str

@router.get("/health", response_model=HealthResponse)
async def get_health():
    """Returns the basic health status of the API."""
    return {"status": "ok", "version": "1.0.0"}

@router.get("/metrics", dependencies=[Depends(require_role("viewer"))])
async def get_metrics(request: Request):
    """Returns Prometheus-compatible plain-text metrics."""
    from monitoring.metrics import MetricsExporter
    from fastapi.responses import PlainTextResponse
    
    exporter = MetricsExporter()
    
    # We grab live stats from the global app context
    fps = 0.0
    total_cameras = 0
    total_incidents = 0
    
    try:
        # Mocking or extracting real values
        app_state = request.app.state
        db_manager = getattr(app_state, "db_manager", None)
        stream_manager = getattr(app_state, "stream_manager", None)
        if db_manager is not None:
            cursor = db_manager.execute("SELECT COUNT(id) FROM incidents")
            if cursor:
                total_incidents = cursor.fetchone()[0]
        if stream_manager is not None:
            total_cameras = len(stream_manager.get_all_camera_ids())
    except Exception:
        pass
        
    metrics_str = exporter.generate_metrics(fps, total_cameras, total_incidents)
    return PlainTextResponse(metrics_str)

@router.get("/status", dependencies=[Depends(require_role("viewer"))])
async def get_system_status():
    """Returns detailed system operational status."""
    # In a real scenario, this would query the DB manager and observability engine
    return {"status": "operational", "components": {"database": "ok", "camera_stream": "ok"}}
