from flask import request, jsonify
from application import app
import pickle
import numpy as np
import os

# Modeli yükle
model_path = os.path.join(os.path.dirname(__file__), 'lgbm.pkl')
with open(model_path, 'rb') as file:
    model = pickle.load(file)


@app.route('/api/v1/predict', methods=['POST'])
def predict():
    try:
        # JSON formatındaki girdiyi al
        body = request.get_json()
        print(f"Received body: {body}")

        # Özellikleri bir dict olarak al
        concat_data = {
            "num_lanes": body['num_lanes'],
            "curvature": body['curvature'],
            "speed_limit": body['speed_limit'],
            "road_signs_present": body['road_signs_present'],
            "public_road": body['public_road'],
            "holiday": body['holiday'],
            "school_season": body['school_season'],
            "num_reported_accidents": 4,
            "road_type_encoded": body['road_type'],
            "time_of_day_encoded": body['time_of_day'],
            "weather_encoded": body['weather'],
            "lighting_encoded": body['lighting']
        }

        # Özellik türetme işlemleri
        concat_data['curvature_risk'] = concat_data['curvature'] / concat_data['num_lanes']

        # Görüş mesafesi (Visibility Risk) hesaplama
        if (concat_data['weather_encoded'] in [1, 2]) and (concat_data['lighting_encoded'] == 2):
            concat_data['Visibility_Risk_Score'] = 3
        elif (concat_data['weather_encoded'] in [1, 2]) and (concat_data['lighting_encoded'] == 1):
            concat_data['Visibility_Risk_Score'] = 2
        elif (concat_data['weather_encoded'] in [1, 2]) or (concat_data['lighting_encoded'] == 2):
            concat_data['Visibility_Risk_Score'] = 1
        else:
            concat_data['Visibility_Risk_Score'] = 0

        # Diğer özellikler
        concat_data['speed_per_lane'] = concat_data['speed_limit'] / concat_data['num_lanes']
        concat_data['active_school_day'] = 1 if (concat_data['school_season'] == 1 and concat_data['holiday'] == 0) else 0
        concat_data['density_risk_score'] = concat_data['speed_per_lane'] * (concat_data['curvature'] + 1)
        concat_data['road_type_risk'] = 1 if concat_data['road_type_encoded'] != 0 else 0
        concat_data['public_risk'] = 1 if concat_data['public_road'] == 0 else 0
        concat_data['signs_risk'] = 1 if concat_data['road_signs_present'] == 0 else 0

        concat_data['road_risk'] = (
            concat_data['road_type_risk'] +
            concat_data['public_risk'] +
            concat_data['signs_risk']
        )
        concat_data['visibility_risk_score'] = concat_data['Visibility_Risk_Score']

        # Model için özellik sıralaması
        final_features = [
            concat_data['num_lanes'],
            concat_data['curvature'],
            concat_data['speed_limit'],
            concat_data['road_signs_present'],
            concat_data['public_road'],
            concat_data['holiday'],
            concat_data['school_season'],
            concat_data['num_reported_accidents'],
            concat_data['road_type_encoded'],
            concat_data['time_of_day_encoded'],
            concat_data['weather_encoded'],
            concat_data['lighting_encoded'],
            concat_data['curvature_risk'],
            concat_data['speed_per_lane'],
            concat_data['active_school_day'],
            concat_data['density_risk_score'],
            concat_data['road_type_risk'],
            concat_data['public_risk'],
            concat_data['signs_risk'],
            concat_data['road_risk'],
            concat_data['visibility_risk_score']
        ]

        # Model girişi numpy array'e çevir
        input_features_np = np.array(final_features).reshape(1, -1)
        prediction = model.predict(input_features_np)[0]

        print(f"Prediction: {prediction}")

        # Tahmin sonucunu JSON formatında döndür
        return jsonify({
            "prediction": float(prediction),
            "details": {
                "curvature_risk": concat_data['curvature_risk'],
                "visibility_risk_score": concat_data['visibility_risk_score'],
                "density_risk_score": concat_data['density_risk_score'],
                "road_risk": concat_data['road_risk']
            }
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500
