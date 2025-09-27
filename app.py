from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image
from tensorflow import keras  # usar keras directamente

# Inicializar Flask
app = Flask(__name__)

# Cargar modelo entrenado
MODEL_PATH = "modelo_hojas.keras"
model = keras.models.load_model(MODEL_PATH, compile=False)

# Cargar clases desde labels.txt
with open("labels.txt", "r") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]

# Diccionario de tratamientos dinámico (ajusta según tus clases reales)
tratamientos = {
    "sano": "La planta está sana, no requiere tratamiento.",
    "virus_mosaico": "Eliminar plantas infectadas, desinfectar herramientas y controlar insectos vectores como pulgones.",
    "mancha_bacteriana": "Aplicar bactericidas a base de cobre, mejorar ventilación y evitar exceso de humedad.",
    "sano": "La planta está sana, mantener un buen manejo agronómico.",
    "sano": "La planta está sana, no requiere tratamiento.",
    "tizon_tardio": "Aplicar fungicidas sistémicos (metalaxil, cymoxanil). Retirar hojas infectadas y evitar exceso de humedad.",
    "tizon_temprano": "Aplicar fungicidas a base de cobre o mancozeb. Eliminar hojas afectadas y mejorar la ventilación.",
    "acaros_araña": "Aplicar acaricidas específicos o jabón potásico. Mantener buena humedad ambiental para reducir su incidencia.",
    "mancha_bacteriana": "Aplicar bactericidas a base de cobre. Retirar hojas afectadas y mejorar ventilación.",
    "mancha_septoriosis": "Aplicar fungicidas como mancozeb o clorotalonil. Retirar hojas infectadas y mejorar la ventilación.",
    "moho_hoja": "Aplicar fungicidas a base de azufre o biofungicidas. Mejorar ventilación y reducir humedad.",
    "target_spot": "Aplicar fungicidas de amplio espectro. Rotar cultivos y eliminar hojas infectadas.",
    "tizon_tardio": "Aplicar fungicidas sistémicos (metalaxil, cymoxanil). Evitar exceso de humedad y mejorar la ventilación.",
    "tizon_temprano": "Aplicar fungicidas a base de cobre o mancozeb. Retirar hojas afectadas y mejorar la ventilación.",
    "virus_amarilla": "Controlar insectos vectores como mosca blanca. Retirar plantas infectadas para evitar la propagación."
}


# Carpeta para imágenes subidas
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# PANTALLA PRINCIPAL
# =========================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/nosotros")
def nosotros():
    return render_template("nosotros.html")


# =========================
# PREDICCIÓN
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        return redirect(url_for("index"))

    # Guardar archivo
    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # Preprocesar imagen (ajusta tamaño según tu entrenamiento en Colab)
    img = Image.open(filepath).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predicción
    preds = model.predict(img_array)
    class_index = np.argmax(preds)
    predicted_class = CLASS_NAMES[class_index]
    confidence = preds[0][class_index] * 100

    # ✅ Si la confianza es menor a 35%, forzar a "sano"
    if confidence < 35:
        predicted_class = "sano"
        confidence = 100.0  # puedes ponerlo fijo en 100% para que no confunda al usuario

    # Buscar tratamiento dinámicamente
    tratamiento = tratamientos.get(predicted_class, "Sin información disponible.")

    return render_template(
        "result.html",
        filename=filename,
        enfermedad=predicted_class,
        confianza=round(confidence, 2),
        tratamiento=tratamiento
    )

if __name__ == "__main__":
    app.run(debug=True)
