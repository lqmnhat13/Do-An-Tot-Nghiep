"""Chạy VQAService thật (guardrail + Qwen2.5-VL MLX + guardrail câu trả lời) trên ca thực tế.

Chạy từ gốc repo: python evaluation/benchmarks/eval_vqa_thuc_te.py <thư_mục>
<thư_mục>/anh/*.jpg là ảnh, <thư_mục>/ca_thu.json là danh sách {anh, hoi, loai, dung}
(mẫu: evaluation/results/real_data/2026-12-07/vqa_thuc_te_ca_thu.json); ghi <thư_mục>/ket_qua.json.
Ảnh dùng 2026-12-07: 12 cảnh NYU labeled, khung webcam/iPhone, bản tối/rung/ngược sáng/nghiêng/chĩa
xuống sàn của 4 cảnh, một tờ giấy dán tường có chữ (không đưa vào repo).
"""
import json, sys, time, os
import cv2, numpy as np, yaml
sys.path.insert(0, os.getcwd())
from src.vqa.vqa_service import VQAService
from src.contracts.request import VQARequest
from src.detection.class_filter import ClassFilter

S = sys.argv[1]; A = S + "/anh/"
mcfg = yaml.safe_load(open("configs/model_config.yaml"))
v = mcfg["vqa"]
svc = VQAService(device="mps", use_vlm=True, backend_name=v["backend"], lazy_load=True, mlx_vlm_config=v["mlx_vlm"])

# Ngữ cảnh dự phòng giống app: tên tiếng Việt + hướng từ YOLO vật cản.
from ultralytics import YOLO
yolo = YOLO("models/weights/yolov8s.pt")
cf = ClassFilter(enabled_classes=mcfg["detection"]["enabled_classes"])
def context(img):
    r = yolo.predict(img, conf=0.35, device="mps", verbose=False)[0]; objs = []
    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
        name = yolo.names[int(c)]
        if name not in cf.enabled_classes: continue
        cx = (b[0] + b[2]) / 2 / img.shape[1]
        objs.append({"name": cf.get_vietnamese_name(name), "direction": "LEFT" if cx < .33 else "RIGHT" if cx > .67 else "CENTER", "proximity": "không rõ"})
    return {"detected_classes": [o["name"] for o in objs], "spatial_objects": objs}

def to_pipeline(img):  # như CameraManager: vùng giữa 4:3 rồi 640x480
    h, w = img.shape[:2]
    if abs(w / h - 4 / 3) > 0.01:
        nw = int(h * 4 / 3); x = (w - nw) // 2; img = img[:, x:x + nw]
    return cv2.resize(img, (640, 480))

raw = {}
orig = svc.backend.answer
def spy(image, q):
    try:
        out = orig(image, q); raw["text"] = out; raw["err"] = None; return out
    except Exception as e:
        raw["text"] = None; raw["err"] = str(e); raise
svc.backend.answer = spy

cases = json.load(open(S + "/ca_thu.json"))
images = {}
results = []
for c in cases:
    if c["anh"] not in images:
        images[c["anh"]] = to_pipeline(cv2.imread(A + c["anh"]))
    img = images[c["anh"]]
    raw.clear()
    t = time.monotonic()
    res = svc.answer(VQARequest(request_id="x", image=img, question=c["hoi"]), visual_context=context(img))
    dt = time.monotonic() - t
    row = {**c, "tra_loi": res.answer, "model_tho": raw.get("text"), "loi_model": raw.get("err"), "giay": round(dt, 2),
           "goi_model": bool(raw)}
    results.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(results, open(S + "/ket_qua.json", "w"), ensure_ascii=False, indent=1)
