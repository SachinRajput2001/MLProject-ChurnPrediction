import pandas as pd
from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load base dataframe, fix tenure_group before dummies
df_1 = pd.read_csv(r"C:\Users\LOQ\Downloads\MLProject-ChurnPrediction-main\MLProject-ChurnPrediction-main\first_telc.csv")
labels = ["{0} - {1}".format(i, i + 11) for i in range(1, 72, 12)]
df_1['tenure_group'] = pd.cut(df_1['tenure'].astype(int), range(1, 80, 12), right=False, labels=labels)
df_1 = df_1.drop(columns=['tenure'])

# Load trained model
model = pickle.load(open(r"MLProject-ChurnPrediction-main\model.sav", "rb")) 

# Load the saved feature order from training
with open("MLProject-ChurnPrediction-main\model_features_order.pkl", 'rb') as f:
    feature_order = pickle.load(f)

cat_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'tenure_group']
num_cols = ['MonthlyCharges', 'TotalCharges']

@app.route("/")
def loadPage():
    return render_template('home.html')

@app.route("/", methods=['POST'])
def predict():
    input_features = [
        request.form['query1'],              # SeniorCitizen
        float(request.form['query2']),       # MonthlyCharges
        float(request.form['query3']),       # TotalCharges
        request.form['query4'],              # gender
        request.form['query5'],              # Partner
        request.form['query6'],              # Dependents
        request.form['query7'],              # PhoneService
        request.form['query8'],              # MultipleLines
        request.form['query9'],              # InternetService
        request.form['query10'],             # OnlineSecurity
        request.form['query11'],             # OnlineBackup
        request.form['query12'],             # DeviceProtection
        request.form['query13'],             # TechSupport
        request.form['query14'],             # StreamingTV
        request.form['query15'],             # StreamingMovies
        request.form['query16'],             # Contract
        request.form['query17'],             # PaperlessBilling
        request.form['query18'],             # PaymentMethod
        int(request.form['query19'])         # tenure
    ]
    columns = [
        'SeniorCitizen','MonthlyCharges','TotalCharges','gender','Partner','Dependents',
        'PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract',
        'PaperlessBilling','PaymentMethod','tenure'
    ]
    new_df = pd.DataFrame([input_features], columns=columns)
    new_df['tenure_group'] = pd.cut(new_df['tenure'].astype(int), range(1, 80, 12), right=False, labels=labels)
    new_df = new_df.drop(columns=['tenure'])

    dummy_input = pd.get_dummies(new_df[cat_cols])
    numeric_input = new_df[num_cols]

    final_input = pd.concat([numeric_input, dummy_input], axis=1)

    # --- Align FEATURES IN EXACT ORDER ---
    final_input = final_input.reindex(columns=feature_order, fill_value=0)

    # --- Model prediction ---
    prediction = model.predict(final_input)
    probability = model.predict_proba(final_input)[0][1] * 100

    if prediction[0] == 1:
        o1 = "This customer is likely to be churned!!"
    else:
        o1 = "This customer is likely to continue!!"
    o2 = f"Confidence: {probability:.2f}%"

    return render_template(
        'home.html',
        output1=o1, output2=o2,
        **{f'query{i}': request.form.get(f'query{i}', '') for i in range(1, 20)}
    )

if __name__ == '__main__':
    app.run(debug=True)
