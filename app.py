from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model and scaler
model_path = os.path.join("models", "best_model.pkl")
model = joblib.load(model_path)

# Load scaler (cần lưu scaler từ notebook)
try:
    scaler_path = os.path.join("models", "scaler.pkl")
    scaler = joblib.load(scaler_path)
except:
    # Fallback: tạo scaler mặc định nếu không tìm thấy
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    print("Warning: Sử dụng scaler mặc định - có thể ảnh hưởng đến độ chính xác")

# Feature names that were selected by SelectKBest (k=6) from the training
SELECTED_FEATURES = ["Glucose", "SkinThickness", "Insulin", "BMI", "Age", "Glucose_DPF"]

# Features that user needs to input (excluding calculated features)
INPUT_FEATURES = [
    "Glucose",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Feature descriptions for better user understanding
FEATURE_DESCRIPTIONS = {
    "Glucose": "Nồng độ glucose trong máu (mg/dL)",
    "SkinThickness": "Độ dày nếp gấp da sau cánh tay (mm)",
    "Insulin": "Insulin trong huyết thanh (mu U/ml)",
    "BMI": "Chỉ số khối cơ thể (kg/m²)",
    "DiabetesPedigreeFunction": "Hàm phả hệ tiểu đường",
    "Age": "Tuổi (năm)",
}

# Normal ranges for reference
NORMAL_RANGES = {
    "Glucose": "70-99",
    "SkinThickness": "Dưới 20",
    "Insulin": "2-25",
    "BMI": "18.5-24.9",
    "DiabetesPedigreeFunction": "< 0.5",
    "Age": "> 45 có nguy cơ cao",
}

# Median values for imputation (từ training data)
MEDIAN_VALUES = {
    "Glucose": 117.0,
    "BloodPressure": 72.0,
    "SkinThickness": 23.0,
    "Insulin": 30.5,
    "BMI": 32.0,
    "DiabetesPedigreeFunction": 0.3725,
    "Age": 29.0,
}

# Features that cannot be zero medically
CANNOT_BE_ZERO = ["Glucose", "SkinThickness", "Insulin", "BMI", "Age"]


def validate_and_clean_input(input_data):
    """
    Validate input data and replace medically impossible zero values
    """
    cleaned_data = input_data.copy()
    warnings = []

    for feature in CANNOT_BE_ZERO:
        if feature in cleaned_data and cleaned_data[feature] == 0:
            old_value = cleaned_data[feature]
            cleaned_data[feature] = MEDIAN_VALUES[feature]
            warnings.append(
                f"{feature}: Giá trị 0 không hợp lý y tế, đã thay bằng {MEDIAN_VALUES[feature]}"
            )

    # Validation ranges
    validations = {
        "Glucose": (50, 300),
        "SkinThickness": (5, 100),
        "Insulin": (2, 900),
        "BMI": (10, 60),
        "DiabetesPedigreeFunction": (0.0, 3.0),
        "Age": (18, 100),
    }

    for feature, (min_val, max_val) in validations.items():
        if feature in cleaned_data:
            value = cleaned_data[feature]
            if value < min_val or value > max_val:
                warnings.append(
                    f"{feature}: Giá trị {value} nằm ngoài khoảng bình thường ({min_val}-{max_val})"
                )

    return cleaned_data, warnings


@app.route("/")
def index():
    return render_template(
        "index.html",
        features=INPUT_FEATURES,
        descriptions=FEATURE_DESCRIPTIONS,
        ranges=NORMAL_RANGES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input data from form - collect only required features
        input_data = {}
        for feature in INPUT_FEATURES:
            value = float(request.form[feature])
            input_data[feature] = (
                value  # Validate and clean input data (thay thế giá trị 0 không hợp lý)
            )
        cleaned_data, validation_warnings = validate_and_clean_input(input_data)

        # Create engineered feature
        cleaned_data["Glucose_DPF"] = (
            cleaned_data["Glucose"] * cleaned_data["DiabetesPedigreeFunction"]
        )

        # Select only the 6 features used by the model
        model_features = []
        for feature in SELECTED_FEATURES:
            if feature == "Glucose_DPF":
                # Calculate the engineered feature
                model_features.append(cleaned_data["Glucose_DPF"])
            else:
                model_features.append(cleaned_data[feature])

        # Create DataFrame with the 6 selected features
        input_df = pd.DataFrame([model_features], columns=SELECTED_FEATURES)

        # Chuẩn hóa dữ liệu bằng scaler đã được train
        input_scaled = scaler.transform(input_df)

        # Make prediction với dữ liệu đã chuẩn hóa
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]

        # Get confidence scores
        confidence_no_diabetes = prediction_proba[0] * 100
        confidence_diabetes = prediction_proba[1] * 100

        # Determine result
        if prediction == 1:
            result = "Có khả năng mắc bệnh tiểu đường"
            risk_level = "Cao" if confidence_diabetes > 70 else "Trung bình"
            color = "danger" if confidence_diabetes > 70 else "warning"
        else:
            result = "Không có khả năng mắc bệnh tiểu đường"
            risk_level = "Thấp"
            color = "success"

        return jsonify(
            {
                "success": True,
                "prediction": int(prediction),
                "result": result,
                "confidence_no_diabetes": round(confidence_no_diabetes, 2),
                "confidence_diabetes": round(confidence_diabetes, 2),
                "risk_level": risk_level,
                "color": color,
                "warnings": validation_warnings,  # Send warnings to the client
            }
        )

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/sample-data")
def sample_data():
    """Provide sample data for testing"""
    # Read some sample data from the dataset
    try:
        data_path = os.path.join("processed_data", "diabetes.csv")
        df = pd.read_csv(data_path)

        # Remove unnamed columns
        df = df.loc[
            :, ~df.columns.str.contains("^Unnamed")
        ]  # Get a few random samples (only the input features)
        input_features = INPUT_FEATURES
        if all(col in df.columns for col in input_features):
            samples = df[input_features].sample(n=3).to_dict("records")
        else:
            # Fallback to available columns
            available_cols = [col for col in input_features if col in df.columns]
            samples = df[available_cols].sample(n=3).to_dict("records")

        return jsonify({"success": True, "samples": samples})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
