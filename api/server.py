import asyncio
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import uvicorn

from api.routes import system, incidents, cameras, analytics, watchlist
from api.websocket_manager import ws_manager
from api.security import authenticate_websocket_token, websocket_message_allowed, websocket_auth_allowed

app = FastAPI(
    title="SafeWatch API",
    description="REST API and WebSocket event stream for SafeWatch platform.",
    version="2.0.0"
)

_allowed_origins = [value.strip() for value in os.getenv("SAFEWATCH_CORS_ORIGINS", "").split(",") if value.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# Register routes
app.include_router(system.router, prefix="/api/system", tags=["System"])
app.include_router(incidents.router, prefix="/api/incidents", tags=["Incidents"])
app.include_router(cameras.router, prefix="/api/cameras", tags=["Cameras"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(watchlist.router, prefix="/api/watchlist", tags=["Watchlist"])

@app.websocket("/ws/events")
async def websocket_endpoint(websocket: WebSocket):
    """Authenticate the first JSON message before registering for broadcasts."""
    origin = websocket.headers.get("origin")
    if origin and origin not in _allowed_origins:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    registered = False
    try:
        client_key = websocket.client.host if websocket.client else "unknown"
        if not websocket_auth_allowed(client_key):
            await websocket.close(code=1008)
            return
        try:
            auth_message = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
        except (asyncio.TimeoutError, ValueError):
            await websocket.close(code=1008)
            return
        if not isinstance(auth_message, dict) or auth_message.get("type") != "auth":
            await websocket.close(code=1008)
            return
        principal = authenticate_websocket_token(auth_message.get("token"), client_key)
        if principal is None or principal["role"] not in {"viewer", "operator", "admin"}:
            await websocket.close(code=1008)
            return
        await ws_manager.connect(websocket, accept=False)
        registered = True
        while True:
            data = await websocket.receive_text()
            if len(data) > 256 or not websocket_message_allowed(client_key):
                await websocket.close(code=1008)
                break
            if data != "ping":
                await websocket.close(code=1008)
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        if registered:
            await ws_manager.disconnect(websocket)

def start_server(host="127.0.0.1", port=8000):
    """Programmatic entry point for starting the FastAPI server."""
    logger.info(f"Starting SafeWatch API Server on {host}:{port}")
    uvicorn.run("api.server:app", host=host, port=port, log_level="info")

if __name__ == "__main__":
    start_server()
