from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import tensorflow as tf
import numpy as np
import json

from PIL import Image

# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Waste Classification API",
    description="MobileNetV2 Waste Classification",
    version="1.0"
)

# =========================================================
# LOAD MODEL
# =========================================================

saved_model_path = "saved_model"

loaded_model = tf.saved_model.load(saved_model_path)

infer = loaded_model.signatures["serving_default"]

# =========================================================
# LOAD CLASS NAMES
# =========================================================

with open("class_names.json", "r") as f:
    class_names = json.load(f)

# =========================================================
# RECYCLE INFO
# =========================================================

recycle_info = {
    "B3": {
        "status": "Limbah berbahaya",
        "advice": "Simpan di tempat khusus dan jangan dibuang sembarangan."
    },

    "kaca": {
        "status": "Bisa didaur ulang",
        "advice": "Pisahkan kaca berdasarkan warna sebelum didaur ulang."
    },

    "kardus": {
        "status": "Bisa didaur ulang",
        "advice": "Lipat kardus agar menghemat ruang penyimpanan."
    },

    "kertas": {
        "status": "Bisa didaur ulang",
        "advice": "Pastikan kertas kering dan bersih sebelum didaur ulang."
    },

    "logam": {
        "status": "Bisa didaur ulang",
        "advice": "Logam dapat dijual ke pengepul untuk didaur ulang."
    },

    "medis": {
        "status": "Limbah medis",
        "advice": "Gunakan penanganan khusus untuk limbah medis."
    },

    "Plastik": {
        "status": "Bisa didaur ulang",
        "advice": "Bersihkan plastik sebelum dimasukkan ke tempat daur ulang."
    }
}

# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Waste Classification API Running",
        "model": "MobileNetV2",
        "status": "success"
    }

# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }

# =========================================================
# PREDICT ENDPOINT
# =========================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        # =================================================
        # LOAD IMAGE
        # =================================================

        image = Image.open(file.file).convert("RGB")

        image = image.resize((224, 224))

        # =================================================
        # PREPROCESS IMAGE
        # =================================================

        image_array = np.array(image, dtype=np.float32)

        image_array = np.expand_dims(image_array, axis=0)

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

        # =================================================
        # PREDICTION
        # =================================================

        tensor = tf.convert_to_tensor(image_array)

        prediction = infer(tensor)

        prediction = list(prediction.values())[0].numpy()[0]

        predicted_index = int(np.argmax(prediction))

        predicted_class = class_names[predicted_index]

        confidence = float(np.max(prediction))

        # =================================================
        # TOP 3 PREDICTIONS
        # =================================================

        top3_idx = np.argsort(prediction)[-3:][::-1]

        top_predictions = []

        for i in top3_idx:

            top_predictions.append({
                "class": class_names[i],
                "confidence": round(float(prediction[i]) * 100, 2)
            })

        # =================================================
        # RECYCLE INFO
        # =================================================

        recycle_data = recycle_info.get(
            predicted_class,
            {
                "status": "Informasi tidak tersedia",
                "advice": "Tidak ada rekomendasi"
            }
        )

        # =================================================
        # RESPONSE
        # =================================================

        return JSONResponse({

            "success": True,

            "prediction": predicted_class,

            "confidence": round(confidence * 100, 2),

            "recycle_status": recycle_data["status"],

            "ai_advice": recycle_data["advice"],

            "top_3_predictions": top_predictions

        })

    except Exception as e:

        return JSONResponse(

            status_code=500,

            content={
                "success": False,
                "error": str(e)
            }
        )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )