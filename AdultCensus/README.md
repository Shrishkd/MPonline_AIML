# Adult Census Income Classification

This project builds an end-to-end Adult Census Income Classification web app.

## Dataset

The project uses the UCI Adult Census dataset. Download the files from:

- https://archive.ics.uci.edu/ml/datasets/adult

Place the following files in `AdultCensus/data/`:

- `adult.data`
- `adult.test`

## Setup

1. Create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Train the model:

```powershell
python train.py
```

3. Run the app:

```powershell
python app.py
```

4. Open the app at `http://127.0.0.1:5000`

## Project Structure

- `app.py` — Flask web app
- `train.py` — training pipeline and model persist
- `model.py` — model utilities and preprocessors
- `requirements.txt` — dependencies
- `templates/index.html` — UI
- `static/style.css` — styling
- `data/` — dataset files
- `models/` — saved model and artifacts
