from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Depends
from typing import List
from pydantic import BaseModel
import cv2
import numpy as np
import os

from api.security import require_role

router = APIRouter()

class WatchlistEntry(BaseModel):
    id: int
    name: str
    category: str

@router.get("/", response_model=List[WatchlistEntry], dependencies=[Depends(require_role("viewer"))])
async def get_watchlist():
    """Get all enrolled persons."""
    from database.db_manager import DatabaseManager
    from recognition.watchlist_manager import WatchlistManager
    
    db = DatabaseManager()
    manager = WatchlistManager(db)
    return manager.get_watchlist()

@router.post("/enroll")
async def enroll_face(
    name: str = Form(...),
    category: str = Form(...),
    file: UploadFile = File(...),
    _principal: dict = Depends(require_role("admin")),
):
    """Enroll a new face via uploaded image."""
    if os.getenv("SAFEWATCH_BIOMETRIC_ENABLED", "false").lower() != "true":
        raise HTTPException(status_code=503, detail="Biometric enrollment is disabled")
    name = name.strip()
    category = category.strip()
    if not name or len(name) > 128 or not category or len(category) > 64:
        raise HTTPException(status_code=422, detail="Invalid name or category")
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted")
    max_upload_bytes = 5 * 1024 * 1024
    contents = await file.read(max_upload_bytes + 1)
    await file.close()
    if not contents or len(contents) > max_upload_bytes:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 5 MiB limit or is empty")
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise HTTPException(status_code=400, detail="Invalid image data")
    height, width = frame.shape[:2]
    if height * width > 20_000_000:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the allowed limit")

    from recognition.face_detector import FaceRecognitionSystem
    recognizer = FaceRecognitionSystem(use_gpu=False)
    faces = recognizer.detect_and_embed(frame)
    if len(faces) != 1:
        raise HTTPException(status_code=400, detail="Exactly one face must be present in the image")

    embedding = faces[0].embedding
    
    from database.db_manager import DatabaseManager
    from recognition.watchlist_manager import WatchlistManager
    db = DatabaseManager()
    manager = WatchlistManager(db)
    
    success = manager.enroll_face(name, category, embedding)
    
    if success:
        return {"status": "success", "message": f"{name} enrolled as {category}."}
    raise HTTPException(status_code=500, detail="Database failure")
