import joblib
from flask import Flask, render_template, url_for, request
from sklearn.neighbors import KNeighborsRegressor
import pandas as pd
import os
app = Flask(__name__)

data = pd.DataFrame({
	'Skills' : [3, 6, 8, 9, 7, 9],
	'Age' : [21, 32, 31, 35, 38, 33],
	'Salary':[6, 9, 10, 11, 5, 10]
})

X = data[['Skills', 'Age']]
y = data['Salary']

model = KNeighborsRegressor(n_neighbors=3)

model.fit(X, y)
joblib.dump(model, 'model.pkl')

res = model.predict([[9, 35]])
print(res)

@app.route('/')
def home():
	return render_template('index.html')
@app.route('/predict', methods = ['POST'])
def predict():
	res=""
	if request.method == 'POST':
		try:
			skills = float(request.form['skills'])
			age = float(request.form['age'])
			res = model.predict([[skills, age]])
		except Exception as e:
			return e

	return render_template('index.html', res=res)

if __name__ == "__main__":
	port = int(os.environ.get("PORT", 5000))
	app.run(host="0.0.0.0", port=port)