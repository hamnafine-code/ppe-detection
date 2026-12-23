from fastapi import FastAPI, UploadFile, File
import numpy as np
import cv2
from ultralytics import YOLO
from src.compliance import check_compliance

app = FastAPI()
model = YOLO("best.pt")
CLASS_NAMES = model.names


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
	img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
	result = model.predict(img, conf=0.4, verbose=False)[0]

	persons, helmets, vests = [], [], []
	for box, cls, conf in zip(
		result.boxes.xyxy.tolist(),
		result.boxes.cls.tolist(),
		result.boxes.conf.tolist(),
	):
		name = CLASS_NAMES[int(cls)].lower()
		item = (*box, conf)
		if name == "person":
			persons.append(item)
		elif name == "helmet":
			helmets.append(item)
		elif name == "vest":
			vests.append(item)

	records = check_compliance(persons, helmets, vests)
	return {
		"workers": len(records),
		"violations": sum(record["violation"] for record in records),
		"details": records,
	}
