import json
import threading
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

app = FastAPI(title="Quan_Tri_SYS Face Service (YuNet + SFace)", version="1.0.0")

YUNET_PATH = "models/face_detection_yunet_2023mar.onnx"
SFACE_PATH = "models/face_recognition_sface_2021dec.onnx"

# Khởi tạo 2 model 1 lần duy nhất lúc bật server (tránh load lại mỗi request)
detector = cv2.FaceDetectorYN.create(
    model=YUNET_PATH,
    config="",
    input_size=(320, 320),
    score_threshold=0.75,   # Ngưỡng tin cậy phát hiện mặt
    nms_threshold=0.3,
    top_k=5000,
)
recognizer = cv2.FaceRecognizerSF.create(model=SFACE_PATH, config="")

# Khóa luồng (Thread Lock): bắt buộc vì detector.setInputSize() thay đổi trạng thái dùng chung
model_lock = threading.Lock()


def decode_and_resize(image_bytes: bytes, max_width: int = 800) -> np.ndarray:
    """Giải mã bytes JPEG/PNG và thu nhỏ nếu ảnh điện thoại quá to để xử lý nhanh (~40ms)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không thể giải mã file ảnh.")
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def extract_face_embedding(img: np.ndarray) -> tuple[int, Optional[np.ndarray], Optional[dict]]:
    """
    Trả về: (số_khuôn_mặt, vector_128_chiều, thông_tin_khung_mặt)
    - Nếu 0 mặt hoặc >1 mặt -> vector = None
    """
    h, w = img.shape[:2]
    with model_lock:
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)
        if faces is None or len(faces) == 0:
            return 0, None, None
        if len(faces) > 1:
            return len(faces), None, None

        face = faces[0]
        # Căn chỉnh khuôn mặt dựa trên 5 điểm mốc (2 mắt, mũi, 2 khóe miệng) của YuNet
        aligned_face = recognizer.alignCrop(img, face)
        # Trích xuất vector 128 chiều bằng SFace
        feature = recognizer.feature(aligned_face).flatten().astype(np.float32)

    box = {
        "x": int(face[0]),
        "y": int(face[1]),
        "w": int(face[2]),
        "h": int(face[3]),
        "confidence": round(float(face[14]), 4),
    }
    return 1, feature, box


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Tính độ giống giữa 2 vector (từ -1 đến 1; càng gần 1 càng giống nhau)."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


@app.get("/health")
def health():
    return {"status": "ok", "models": ["yunet_2023mar", "sface_2021dec"]}


@app.post("/embed")
async def api_embed(image: UploadFile = File(...)):
    """
    Dùng khi đăng ký khuôn mặt mẫu (HLV upload ảnh hoặc chụp từ thiết bị ENROLL_FACE).
    Trả về vector 128 số để Backend lưu vào bảng face_templates.
    """
    t0 = time.perf_counter()
    img = decode_and_resize(await image.read())
    face_count, vec, box = extract_face_embedding(img)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "face_count": face_count,
        "embedding": vec.tolist() if vec is not None else None,
        "face_box": box,
        "elapsed_ms": elapsed_ms,
    }


@app.post("/verify")
async def api_verify(
    image: UploadFile = File(...),
    templates_json: str = Form(..., description="JSON mảng các vector 128 chiều của chủ thẻ"),
    others_json: str = Form(
        default="[]",
        description='JSON mảng [{"student_id": "HV001", "embedding": [...]}] của người đã điểm danh trong phiên',
    ),
):
    """
    Dùng khi điểm danh:
    1. So khớp 1:1 với các vector mẫu của chủ thẻ -> trả về score cao nhất.
    2. So chéo với những người đã điểm danh trong phiên -> phát hiện quét hộ (SUSPECT_PROXY).
    """
    t0 = time.perf_counter()
    try:
        templates = json.loads(templates_json)
        others = json.loads(others_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="templates_json hoặc others_json không đúng định dạng JSON.")

    img = decode_and_resize(await image.read())
    face_count, vec, box = extract_face_embedding(img)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    if face_count != 1 or vec is None:
        return {
            "face_count": face_count,
            "score": None,
            "suspect_student_id": None,
            "suspect_score": None,
            "embedding": None,
            "elapsed_ms": elapsed_ms,
        }

    # 1. Tính điểm giống cao nhất với các ảnh mẫu của chính chủ thẻ
    best_score = 0.0
    for tpl in templates:
        sim = cosine_similarity(vec, np.array(tpl, dtype=np.float32))
        if sim > best_score:
            best_score = sim

    # 2. So chéo với những học viên đã điểm danh trong phiên để phát hiện quét hộ
    suspect_id = None
    suspect_score = 0.0
    for item in others:
        sim = cosine_similarity(vec, np.array(item["embedding"], dtype=np.float32))
        if sim > suspect_score:
            suspect_score = sim
            suspect_id = item["student_id"]

    # Chỉ báo nghi vấn quét hộ nếu giống người khác vượt ngưỡng 0.42
    if suspect_score < 0.42:
        suspect_id = None
        suspect_score = None
    else:
        suspect_score = round(suspect_score, 4)

    return {
        "face_count": 1,
        "score": round(best_score, 4),
        "suspect_student_id": suspect_id,
        "suspect_score": suspect_score,
        "embedding": vec.tolist(),
        "face_box": box,
        "elapsed_ms": elapsed_ms,
    }



#uvicorn main:app --reload --port 8002