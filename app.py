from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import base64
import io
from PIL import Image

app = Flask(__name__)

model = load_model("waste_classifier.h5")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        img_base64 = data.get("image")

        img_bytes = base64.b64decode(img_base64)
        img = Image.open(io.BytesIO(img_bytes)).resize((128, 128))  

        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)[0][0]
        label = "Recyclable" if prediction > 0.5 else "Non-Recyclable"

        return jsonify({"prediction": label, "confidence": float(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)})
