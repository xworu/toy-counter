from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from openpyxl import Workbook
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
from collections import Counter
from PIL import Image
import uuid
import json
import os
from datetime import datetime


# --- init ---
app = FastAPI()
model = YOLO("model/best.pt")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

HISTORY_FILE = "history.json"
os.makedirs("static/results", exist_ok=True)

# --- utils ---
def save_history(record):
    # если файла нет — создаём
    if not os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "w") as f:
            json.dump([], f)

    # читаем аккуратно
    with open(HISTORY_FILE, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = []

    data.append(record)

    with open(HISTORY_FILE, "w") as f:
        json.dump(data, f, indent=2)

# --- routes ---
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/detect", response_class=HTMLResponse)
async def detect(request: Request, file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")

    results = model(
        img,
        conf=0.5,
        iou=0.45,
        max_det=15
    )

    # подсчёт объектов
    counts = Counter()
    for box in results[0].boxes:
        cls = int(box.cls)
        counts[model.names[cls]] += 1

    # подсчет всех объектов
    total_objects = sum(counts.values())

    # подробности детекции
    detections = []
    for box in results[0].boxes:
        detections.append({
        "class": model.names[int(box.cls[0])],
        "confidence": float(box.conf[0]),
        "bbox": box.xyxy[0].tolist()
        })


    # сохранить результат
    filename = f"{uuid.uuid4().hex}.jpg"
    save_path = f"static/results/{filename}"
    results[0].plot(save=True, filename=save_path)

    # сохранить историю
    save_history({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file": file.filename,
        "total_objects": total_objects,
        "counts": counts,
        "detections": detections
        })


    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result_image": save_path,
            "counts": counts
        }
    )

@app.get("/export/excel")
def export_excel():
    history_file = "history.json"

    if not os.path.exists(history_file):
        return {"error": "История пуста"}

    with open(history_file, "r") as f:
        data = json.load(f)

    wb = Workbook()
    ws = wb.active
    ws.title = "Toy detection history"

    # заголовки
    ws.append([
        "Time",
        "File",
        "Total objects",
        "Class",
        "Count"
    ])

    # данные
    for record in data:
        time = record.get("time")
        file = record.get("file")
        total = record.get("total_objects", 0)
        counts = record.get("counts", {})

        for cls, cnt in counts.items():
            ws.append([time, file, total, cls, cnt])

    excel_path = "history.xlsx"
    wb.save(excel_path)

    return FileResponse(
        excel_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="toy_detection_history.xlsx"
    )

