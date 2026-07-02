from flask import Flask, render_template, request, jsonify
from predict import predict
import os
import uuid

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
THRESHOLD = 0.22

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def classify():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    filename = str(uuid.uuid4()) + ".jpg"
    path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(path)

    try:

        score, feats = predict(path)

        print("\n==============================")
        print("Prediction Debug")
        print("==============================")
        print(f"Score : {score:.4f}")
        print()

        for key, value in feats.items():
            print(f"{key:25}: {value:.3f}")

        print("==============================\n")

        label = "PHOTO OF SCREEN" if score >= THRESHOLD else "REAL PHOTO"

        return jsonify({
            "score": round(score * 100, 2),
            "label": label
        })

    except Exception as e:

        print("\nPrediction Error")
        print(e)

        return jsonify({
            "error": str(e)
        }), 500

    finally:

        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    app.run(debug=True)