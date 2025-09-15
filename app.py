from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('model/career_model.pkl', 'rb'))

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/form')
def form():
    return render_template('form.html')

@app.route('/result', methods=['POST'])
def result():
    try:
        inputs = [
            float(request.form['maths']),
            float(request.form['physics']),
            float(request.form['chemistry']),
            float(request.form['biology']),
            float(request.form['english']),
            float(request.form['cs']),
            float(request.form['economics']),
            float(request.form['psychology']),
            float(request.form['history']),
            float(request.form['business'])
        ]

        final_input = np.array([inputs])
        prediction = model.predict(final_input)

        career_map = {
            0: ['Software Developer', 'ML Engineer'],
            1: ['Doctor', 'Biologist'],
            2: ['Writer', 'Content Strategist'],
            3: ['Psychologist', 'Counselor'],
            4: ['Economist', 'Investment Banker'],
            5: ['Historian', 'Civil Services'],
        }

        careers = career_map.get(prediction[0], ['Software Engineer'])

        return render_template('result.html', careers=careers)

    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == '__main__':
    app.run(debug=True)
