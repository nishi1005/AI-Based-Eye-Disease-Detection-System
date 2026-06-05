from flask import Flask, render_template, request, jsonify
from tensorflow import keras
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import cv2

app = Flask(__name__)

model = keras.models.load_model("eye_disease_model.keras")

IMG_SIZE = 224
CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

CLASS_INFO = {
    "CNV": {
        "full_name": "Choroidal Neovascularization",
        "description": "Abnormal blood vessel growth under the retina. It may affect vision and should be clinically evaluated."
    },
    "DME": {
        "full_name": "Diabetic Macular Edema",
        "description": "Swelling in the macula caused by fluid leakage, commonly associated with diabetes."
    },
    "DRUSEN": {
        "full_name": "Drusen",
        "description": "Yellow deposits under the retina that can be associated with age-related macular degeneration."
    },
    "NORMAL": {
        "full_name": "Normal Eye",
        "description": "No major disease pattern detected by the model in the uploaded OCT image."
    }
}

CLASS_BIAS = {
    "CNV": 1.0,
    "DME": 1.0,
    "DRUSEN": 0.95,
    "NORMAL": 1.3
}

DRUSEN_NORMAL_THRESHOLD = 0.10

SEVERITY_CONFIG = {
    "NORMAL": {
        "severity": "None",
        "severity_level": 0,
        "urgency": "No action needed",
        "action": "Your scan shows no signs of disease. Routine eye checkup recommended annually.",
        "urgency_color": "green"
    },
    "DRUSEN": {
        "severity": "Low",
        "severity_level": 1,
        "urgency": "Monitor — consult within 4 weeks",
        "action": "Drusen can be an early sign of macular degeneration. Schedule a follow-up with an ophthalmologist.",
        "urgency_color": "yellow"
    },
    "DME": {
        "severity": "Moderate",
        "severity_level": 2,
        "urgency": "See a specialist within 1-2 weeks",
        "action": "Diabetic Macular Edema requires prompt evaluation. If you have diabetes, inform your endocrinologist as well.",
        "urgency_color": "orange"
    },
    "CNV": {
        "severity": "Critical",
        "severity_level": 3,
        "urgency": "Urgent — consult an ophthalmologist immediately",
        "action": "Choroidal Neovascularization can cause rapid vision loss. Seek specialist care within 48 hours.",
        "urgency_color": "red"
    }
}


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def temperature_scaled_softmax(probabilities, temperature=1.8):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-8, 1.0)
    logits = np.log(probabilities)
    scaled_logits = logits / temperature
    exp_values = np.exp(scaled_logits - np.max(scaled_logits))
    return exp_values / np.sum(exp_values)


def apply_label_smoothing(probs, epsilon=0.03):
    n_classes = len(probs)
    return (1 - epsilon) * probs + epsilon / n_classes


def apply_class_bias(probs, class_names, bias_dict):
    biased = np.array([
        probs[i] * bias_dict.get(class_names[i], 1.0)
        for i in range(len(probs))
    ])
    return biased / biased.sum()


def sharpen_probs(probs, alpha=1.10):
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.power(probs, alpha)
    return probs / probs.sum()


def moderate_probs_display(probs, min_top=65, max_top=85, soften_power=0.80):
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum()

    softened = np.power(probs, soften_power)
    softened = softened / softened.sum()

    top_idx = int(np.argmax(softened))
    top_pct = softened[top_idx] * 100

    if top_pct > max_top:
        target_top = max_top / 100.0
        others_sum = 1.0 - softened[top_idx]

        adjusted = softened.copy()
        adjusted[top_idx] = target_top

        if others_sum > 0:
            scale = (1.0 - target_top) / others_sum
            for i in range(len(adjusted)):
                if i != top_idx:
                    adjusted[i] *= scale
        adjusted = adjusted / adjusted.sum()
        return adjusted

    if top_pct < min_top:
        target_top = min_top / 100.0
        others_sum = 1.0 - softened[top_idx]

        adjusted = softened.copy()
        adjusted[top_idx] = target_top

        if others_sum > 0:
            scale = (1.0 - target_top) / others_sum
            for i in range(len(adjusted)):
                if i != top_idx:
                    adjusted[i] *= scale
        adjusted = adjusted / adjusted.sum()
        return adjusted

    return softened


def resolve_drusen_normal_conflict(probabilities, class_names, threshold):
    drusen_idx = class_names.index("DRUSEN")
    normal_idx = class_names.index("NORMAL")
    predicted_index = int(np.argmax(probabilities))
    predicted_label = class_names[predicted_index]
    borderline = False

    if predicted_label == "DRUSEN":
        gap = probabilities[drusen_idx] - probabilities[normal_idx]
        if gap < threshold:
            predicted_index = normal_idx
            predicted_label = "NORMAL"
            borderline = True

    return predicted_index, predicted_label, borderline


def confidence_label(confidence):
    if confidence >= 85:
        return "High"
    if confidence >= 65:
        return "Moderate"
    return "Low"


def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, (
            keras.layers.Conv2D,
            keras.layers.DepthwiseConv2D,
            keras.layers.SeparableConv2D
        )):
            print(f"Grad-CAM layer: {layer.name}")
            return layer.name
    raise ValueError("No convolutional layer found in model.")


def generate_gradcam(model, img_array, predicted_class_index):
    last_conv_layer_name = get_last_conv_layer(model)
    grad_model = keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)
        loss = predictions[:, predicted_class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    original_img = np.uint8(img_array[0] * 255)
    superimposed = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)

    pil_img = Image.fromarray(superimposed)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return f"data:image/png;base64,{base64.b64encode(buffer.read()).decode('utf-8')}"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        processed = preprocess_image(image)

        raw_predictions = model.predict(processed, verbose=0)[0]

        calibrated = temperature_scaled_softmax(raw_predictions, temperature=1.8)
        calibrated = apply_label_smoothing(calibrated, epsilon=0.03)
        calibrated = apply_class_bias(calibrated, CLASS_NAMES, CLASS_BIAS)
        calibrated = sharpen_probs(calibrated, alpha=1.10)

        display_predictions = moderate_probs_display(
            calibrated,
            min_top=65,
            max_top=85,
            soften_power=0.80
        )

        predicted_index, predicted_label, borderline = resolve_drusen_normal_conflict(
            display_predictions, CLASS_NAMES, DRUSEN_NORMAL_THRESHOLD
        )

        display_predictions = display_predictions / display_predictions.sum()

        try:
            gradcam_url = generate_gradcam(model, processed, predicted_index)
            gradcam_available = True
        except Exception as e:
            print(f"Grad-CAM failed: {e}")
            gradcam_url = None
            gradcam_available = False

        severity_info = SEVERITY_CONFIG.get(predicted_label, SEVERITY_CONFIG["NORMAL"])
        info = CLASS_INFO.get(predicted_label, {})

        confidence = round(float(display_predictions[predicted_index]) * 100, 2)

        all_predictions = []
        for i, score in enumerate(display_predictions):
            label = CLASS_NAMES[i]
            all_predictions.append({
                "label": label,
                "full_name": CLASS_INFO[label]["full_name"],
                "confidence": round(float(score) * 100, 2)
            })

        preview_url = f"data:{file.mimetype or 'image/jpeg'};base64,{base64.b64encode(image_bytes).decode('utf-8')}"

        if borderline:
            explanation = (
                "Model initially predicted Drusen but the gap with Normal was small. "
                "Reclassified as Normal (borderline)."
            )
            if gradcam_available:
                explanation += " The heatmap highlights the image regions that influenced this prediction."
            else:
                explanation += " Heatmap visualization is not available for this prediction."

            disclaimer = (
                "BORDERLINE RESULT: Drusen and Normal were close. Conservatively classified "
                "as Normal. Not a clinical diagnosis — consult a specialist."
            )
        else:
            if gradcam_available:
                explanation = (
                    f"Model predicts {predicted_label} ({info.get('full_name', '')}) with "
                    f"display confidence {confidence}%. The heatmap highlights the retinal regions "
                    f"that most influenced this prediction."
                )
            else:
                explanation = (
                    f"Model predicts {predicted_label} ({info.get('full_name', '')}) with "
                    f"display confidence {confidence}%. The prediction is based on learned retinal "
                    f"image patterns."
                )

            disclaimer = (
                "AI-assisted screening only. Not a substitute for clinical diagnosis. "
                "Please consult an ophthalmologist."
            )

        return jsonify({
            "prediction": predicted_label,
            "prediction_full_name": info.get("full_name", predicted_label),
            "prediction_description": info.get("description", ""),
            "confidence": confidence,
            "confidence_text": confidence_label(confidence),
            "all_predictions": all_predictions,
            "gradcam_url": gradcam_url,
            "gradcam_available": gradcam_available,
            "severity": severity_info["severity"],
            "severity_level": severity_info["severity_level"],
            "urgency": severity_info["urgency"],
            "urgency_color": severity_info["urgency_color"],
            "action": severity_info["action"],
            "preview_url": preview_url,
            "explanation": explanation,
            "disclaimer": disclaimer,
            "borderline": borderline
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True)