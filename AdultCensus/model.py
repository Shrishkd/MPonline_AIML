import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump, load

DATA_COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country'
]
TARGET_COLUMN = 'income'
MODEL_DIR = Path(__file__).resolve().parent / 'models'
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / 'adult_income_model.joblib'
PREPROCESSOR_PATH = MODEL_DIR / 'adult_preprocessor.joblib'

CATEGORICAL_FEATURES = [
    'workclass', 'education', 'marital-status', 'occupation',
    'relationship', 'race', 'sex', 'native-country'
]
NUMERICAL_FEATURES = [
    'age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week'
]


def load_data(data_dir: str = 'data') -> pd.DataFrame:
    data_dir = Path(data_dir)
    train_path = data_dir / 'adult.data'
    test_path = data_dir / 'adult.test'

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found. Place adult.data and adult.test in {data_dir.resolve()}"
        )

    train = pd.read_csv(train_path, names=DATA_COLUMNS + [TARGET_COLUMN], sep=',', skipinitialspace=True)
    test = pd.read_csv(test_path, names=DATA_COLUMNS + [TARGET_COLUMN], sep=',', skipinitialspace=True, skiprows=1)
    test[TARGET_COLUMN] = test[TARGET_COLUMN].str.replace('.', '', regex=False)

    data = pd.concat([train, test], ignore_index=True)
    data = data.replace('?', np.nan)
    return data


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERICAL_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )


def train_model(data_dir: str = 'data') -> None:
    df = load_data(data_dir)
    df = df.dropna(subset=NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN].apply(lambda x: 1 if x.strip() == '>50K' else 0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_transformed, y_train)

    y_pred = model.predict(X_test_transformed)
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=['<=50K', '>50K']))

    dump(model, MODEL_PATH)
    dump(preprocessor, PREPROCESSOR_PATH)
    print(f'Model saved to {MODEL_PATH}')
    print(f'Preprocessor saved to {PREPROCESSOR_PATH}')


def load_model() -> tuple[RandomForestClassifier, ColumnTransformer]:
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError('Model artifacts not found. Run train.py first.')

    model = load(MODEL_PATH)
    preprocessor = load(PREPROCESSOR_PATH)
    return model, preprocessor


def predict(input_data: dict) -> str:
    model, preprocessor = load_model()
    df = pd.DataFrame([input_data])
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    X_transformed = preprocessor.transform(X)
    prediction = model.predict(X_transformed)[0]
    return '>50K' if prediction == 1 else '<=50K'
