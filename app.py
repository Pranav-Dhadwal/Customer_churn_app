# ==============================================================================
# app.py
# ==============================================================================
import os
import json
import pandas as pd
from flask import Flask, render_template, request, send_file, redirect, url_for
from werkzeug.utils import secure_filename
from src.pipeline.predict_pipeline import PredictPipeline

app = Flask(__name__, template_folder="UI_templates")
app.config['UPLOAD_FOLDER'] = os.path.join("artifacts", "uploads")
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Instantiate once at startup — model and artifacts loaded only once
predict_pipeline = PredictPipeline()


# --------------------------------------------------------------------------
# 1. Landing Page
# --------------------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')


# --------------------------------------------------------------------------
# 2. Single Prediction
# --------------------------------------------------------------------------
@app.route('/predict', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('single_prediction.html')

    try:
        web_data = {
            'Gender':            [request.form.get('gender')],
            'Senior Citizen':    [request.form.get('seniority', 'No')],
            'Partner':           [request.form.get('partner')],
            'Dependents':        [request.form.get('dependents')],
            'Tenure Months':     [int(request.form.get('tenure', 0))],
            'Phone Service':     [request.form.get('phone_service')],
            'Multiple Lines':    [request.form.get('multiple_lines')],
            'Internet Service':  [request.form.get('internet_service')],
            'Online Security':   [request.form.get('online_security')],
            'Online Backup':     [request.form.get('online_backup')],
            'Device Protection': [request.form.get('device_protection')],
            'Tech Support':      [request.form.get('tech_support')],
            'Streaming TV':      [request.form.get('streaming_tv')],
            'Streaming Movies':  [request.form.get('streaming_movies')],
            'Contract':          [request.form.get('contract')],
            'Paperless Billing': [request.form.get('paperless_billing')],
            'Payment Method':    [request.form.get('payment_method')],
            'Monthly Charges':   [float(request.form.get('monthly_charges', 0.0))],
            'Total Charges':     [float(request.form.get('total_charges', 0.0))]
        }

        res = predict_pipeline.predict(pd.DataFrame(web_data))

        prediction_label = res['predictions'][0]
        verdict     = "🔴 LIKELY TO CHURN" if prediction_label == "LIKELY TO CHURN" else "🟢 LIKELY TO STAY"
        color_class = "text-red-400 bg-red-500/10 border-red-500/20" if prediction_label == "LIKELY TO CHURN" else "text-emerald-400 bg-emerald-500/10 border-emerald-500/20"

        result_package = {
            "verdict":     verdict,
            "risk_tier":   res['risk_tiers'][0],
            "probability": res['probabilities'][0],
            "confidence":  res['confidence_levels'][0],
            "color_class": color_class
        }

        return render_template('single_prediction.html', result=result_package)

    except Exception as e:
        error_package = {
            "verdict":     "❌ Execution Failed",
            "risk_tier":   "Processing Error",
            "probability": str(e),
            "color_class": "text-red-400 bg-red-500/10 border-red-500/20"
        }
        return render_template('single_prediction.html', result=error_package)


# --------------------------------------------------------------------------
# 3. Batch Prediction
# --------------------------------------------------------------------------
@app.route('/batch', methods=['GET', 'POST'])
def batch_prediction():
    if request.method == 'GET':
        return render_template('batch_prediction.html')

    if 'file' not in request.files:
        return render_template('batch_prediction.html', error="No file selected.")

    file = request.files['file']
    if file.filename == '':
        return render_template('batch_prediction.html', error="No file selected.")

    if not file.filename.endswith('.csv'):
        return render_template('batch_prediction.html', error="Invalid format. Please upload a .csv file.")

    try:
        filename  = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        df = pd.read_csv(file_path)

        # Drop leakage/output columns if present in uploaded file
        drop_cols   = ['Churn', 'Churn Value', 'Churn Score', 'Customer ID', 'CustomerID',
                       'CLTV', 'Churn Reason', 'Risk_Tier_Assessment', 'Churn_Probability',
                       'Prediction', 'Confidence_Level']
        features_df = df.drop(columns=drop_cols, errors='ignore')

        res = predict_pipeline.predict(features_df)

        # Attach results to valid rows only
        valid_count   = len(res['predictions'])
        invalid_count = len(res['invalid_rows'])

        df_valid = df.iloc[:valid_count].copy()
        df_valid['Risk_Tier_Assessment'] = res['risk_tiers']
        df_valid['Churn_Probability']    = res['probabilities']
        df_valid['Prediction']           = res['predictions']
        df_valid['Confidence_Level']     = res['confidence_levels']

        # Save output CSV
        output_filename = f"predictions_{filename}"
        output_path     = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        df_valid.to_csv(output_path, index=False)

        risk_tiers  = res['risk_tiers']
        total       = len(risk_tiers)
        high_count  = risk_tiers.count("HIGH RISK")
        med_count   = risk_tiers.count("MEDIUM RISK")
        low_count   = risk_tiers.count("LOW RISK")

        summary_results = {
            "total":        total,
            "invalid":      invalid_count,
            "low":          low_count,
            "medium":       med_count,
            "high":         high_count,
            "low_pct":      round((low_count  / total) * 100, 1) if total > 0 else 0,
            "medium_pct":   round((med_count  / total) * 100, 1) if total > 0 else 0,
            "high_pct":     round((high_count / total) * 100, 1) if total > 0 else 0,
            "download_file": output_filename
        }

        return render_template('batch_prediction.html', result=summary_results)

    except Exception as e:
        return render_template('batch_prediction.html', error=f"Batch processing failed: {str(e)}")


@app.route('/download/<filename>')
def download_file(filename):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return redirect(url_for('batch_prediction'))


# --------------------------------------------------------------------------
# 4. Model Status
# --------------------------------------------------------------------------
@app.route('/status')
def model_status():
    status_data = {
        "model_type": "Unknown", "threshold": 0.5,
        "best_params": {}, "feature_importance": {},
        "accuracy": 0, "precision": 0, "test_recall": 0, "f1": 0,
        "roc_auc": 0, "pr_auc": 0, "balanced_accuracy": 0,
        "mcc": 0, "cohen_kappa": 0, "log_loss": 0, "brier_score": 0,
        "true_positives": 0, "false_negatives": 0,
        "false_positives": 0, "true_negatives": 0,
        "specificity": 0, "miss_rate": 0, "false_discovery_rate": 0,
        "classification_report": "",
        "cv_recall": 0, "overfit_gap": 0, "generalization_gap": 0,
        "all_models_cv_recall": {}, "initial_cv_recall": "N/A"
    }

    meta_path = os.path.join("artifacts", "reports", "champion_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            m = json.load(f)
        for key in status_data:
            if key in m:
                status_data[key] = m[key]
        # champion_name in meta maps to model_type in template
        if "champion_name" in m:
            status_data["model_type"] = m["champion_name"]

    return render_template('model_status.html', status=status_data)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)