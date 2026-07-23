from flask import Flask, render_template, request
from model import predict

app = Flask(__name__)

DEFAULT_INPUT = {
    'age': 37,
    'workclass': 'Private',
    'fnlwgt': 284582,
    'education': 'Bachelors',
    'education-num': 13,
    'marital-status': 'Married-civ-spouse',
    'occupation': 'Exec-managerial',
    'relationship': 'Husband',
    'race': 'White',
    'sex': 'Male',
    'capital-gain': 0,
    'capital-loss': 0,
    'hours-per-week': 40,
    'native-country': 'United-States'
}

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    input_data = DEFAULT_INPUT.copy()

    if request.method == 'POST':
        input_data = {
            'age': int(request.form['age']),
            'workclass': request.form['workclass'],
            'fnlwgt': int(request.form['fnlwgt']),
            'education': request.form['education'],
            'education-num': int(request.form['education-num']),
            'marital-status': request.form['marital-status'],
            'occupation': request.form['occupation'],
            'relationship': request.form['relationship'],
            'race': request.form['race'],
            'sex': request.form['sex'],
            'capital-gain': int(request.form['capital-gain']),
            'capital-loss': int(request.form['capital-loss']),
            'hours-per-week': int(request.form['hours-per-week']),
            'native-country': request.form['native-country']
        }
        prediction = predict(input_data)

    return render_template('index.html', prediction=prediction, input_data=input_data)

if __name__ == '__main__':
    app.run(debug=True)
