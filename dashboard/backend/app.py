"""
FastAPI Dashboard Backend — Real-time gesture monitoring dashboard.

Serves the web dashboard and provides WebSocket streaming
of gesture detection data.
"""

import asyncio
import json
import time
from typing import List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

app = FastAPI(title="Gesture Control Dashboard", version="1.0.0")

# Serve static frontend files
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Connected WebSocket clients
connected_clients: List[WebSocket] = []

# Shared state (updated by main gesture loop)
dashboard_state = {
    "fps": 0,
    "gesture": "none",
    "confidence": 0.0,
    "mode": "default",
    "system_active": True,
    "hands_detected": 0,
    "action_history": [],
    "uptime": 0,
    "start_time": time.time()
}


@app.get("/")
async def root():
    """Serve the dashboard HTML page."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Dashboard frontend not found. Place index.html in dashboard/frontend/"}


@app.get("/api/status")
async def get_status():
    """Get current system status."""
    dashboard_state["uptime"] = time.time() - dashboard_state["start_time"]
    return dashboard_state


@app.get("/api/history")
async def get_history():
    """Get gesture action history."""
    return {"history": dashboard_state["action_history"][-50:]}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time gesture data streaming."""
    await websocket.accept()
    connected_clients.append(websocket)
    print(f"[DASHBOARD] Client connected. Total: {len(connected_clients)}")

    try:
        while True:
            # Send current state every 100ms
            dashboard_state["uptime"] = time.time() - dashboard_state["start_time"]
            await websocket.send_json(dashboard_state)
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        connected_clients.remove(websocket)
        print(f"[DASHBOARD] Client disconnected. Total: {len(connected_clients)}")


async def broadcast_state(state: dict):
    """Broadcast updated state to all connected clients."""
    dashboard_state.update(state)
    disconnected = []
    for client in connected_clients:
        try:
            await client.send_json(dashboard_state)
        except Exception:
            disconnected.append(client)
    for client in disconnected:
        connected_clients.remove(client)


def run_dashboard(host: str = "127.0.0.1", port: int = 8000):
    """Start the dashboard server."""
    import uvicorn
    print(f"[DASHBOARD] Starting at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_dashboard()
