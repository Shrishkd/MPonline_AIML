import json
import os
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from model import load_trained_model, predict_image

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_PATH = 'models/best_model.h5'
CLASS_INDICES_PATH = 'models/class_indices.json'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = None
class_indices = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_class_indices():
    global class_indices
    if class_indices is None:
        if os.path.exists(CLASS_INDICES_PATH):
            with open(CLASS_INDICES_PATH, 'r') as f:
                class_indices = json.load(f)
        else:
            class_indices = {'benign': 0, 'malignant': 1}


def load_model_if_needed():
    global model
    if model is None:
        try:
            model = load_trained_model(MODEL_PATH)
        except FileNotFoundError:
            flash('Model not found. Train the model first using `python train.py`.')
            return False
    return True


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            if not load_model_if_needed():
                return redirect(request.url)

            load_class_indices()
            image = load_img(file_path, target_size=(224, 224))
            image = img_to_array(image) / 255.0
            image = image.reshape((1, 224, 224, 3))

            predicted_label, confidence = predict_image(model, image, class_indices)
            confidence_percent = round(confidence * 100, 2)

            return render_template('index.html', prediction=predicted_label, confidence=confidence_percent, filename=filename)

        flash('Allowed image types are png, jpg, jpeg')
        return redirect(request.url)

    return render_template('index.html')


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    app.run(debug=True)
