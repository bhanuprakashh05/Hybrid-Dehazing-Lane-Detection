import os
import time
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from dehaze import dehaze_image
from lane import detect_lanes
from ultralytics import YOLO

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
UPLOAD_FOLDER = "static/output/"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

# Load YOLO model once at startup
model = YOLO("yolov8n.pt")


# ── Helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_system_alerts(image, dehazed, yolo_results):
    """
    Analyse scene and generate structured system alerts.
    Returns a list of alert dicts with level, icon, message.
    """
    alerts = []
    h, w = image.shape[:2]

    # ── Haze severity ─────────────────────────────────────────────────────────
    gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    haze_score = float(np.std(gray_orig))       # low std → low contrast → heavy haze

    if haze_score < 20:
        alerts.append({
            "level": "critical",
            "icon": "🔴",
            "title": "Severe Haze Detected",
            "message": (
                f"Visibility is critically low (contrast score: {haze_score:.1f}). "
                "Extreme caution required. Reduce speed immediately."
            )
        })
    elif haze_score < 40:
        alerts.append({
            "level": "warning",
            "icon": "🟠",
            "title": "Moderate Haze Detected",
            "message": (
                f"Reduced visibility conditions (contrast score: {haze_score:.1f}). "
                "Use fog lights and maintain safe following distance."
            )
        })
    else:
        alerts.append({
            "level": "info",
            "icon": "🟢",
            "title": "Clear Visibility",
            "message": f"Visibility appears adequate (contrast score: {haze_score:.1f})."
        })

    # ── Dehazing quality check ────────────────────────────────────────────────
    gray_dehazed = cv2.cvtColor(dehazed, cv2.COLOR_BGR2GRAY)
    clarity_gain = float(np.std(gray_dehazed)) - haze_score
    if clarity_gain > 10:
        alerts.append({
            "level": "info",
            "icon": "✅",
            "title": "Dehazing Successful",
            "message": f"Image clarity improved by {clarity_gain:.1f} contrast units after dehazing."
        })
    elif clarity_gain < 0:
        alerts.append({
            "level": "warning",
            "icon": "⚠️",
            "title": "Dehazing Quality Low",
            "message": "Dehazing did not improve clarity significantly. Scene may be uniformly overexposed."
        })

    # ── Object detection alerts ───────────────────────────────────────────────
    if yolo_results and len(yolo_results[0].boxes) > 0:
        boxes = yolo_results[0].boxes
        names = yolo_results[0].names
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        detected = {}

        for cls_id, conf in zip(class_ids, confidences):
            label = names[cls_id]
            detected.setdefault(label, []).append(float(conf))

        # Pedestrian proximity
        person_count = len(detected.get("person", []))
        if person_count > 0:
            max_conf = max(detected["person"])
            alerts.append({
                "level": "critical" if person_count >= 2 else "warning",
                "icon": "🚶",
                "title": f"Pedestrian{'s' if person_count > 1 else ''} Detected",
                "message": (
                    f"{person_count} pedestrian(s) in scene "
                    f"(max confidence: {max_conf:.0%}). "
                    "Slow down and yield."
                )
            })

        # Vehicle proximity / count
        vehicle_labels = {"car", "truck", "bus", "motorcycle", "bicycle"}
        vehicles = {k: v for k, v in detected.items() if k in vehicle_labels}
        total_vehicles = sum(len(v) for v in vehicles.values())
        if total_vehicles > 0:
            summary = ", ".join(f"{len(v)} {k}(s)" for k, v in vehicles.items())
            alerts.append({
                "level": "warning" if total_vehicles >= 3 else "info",
                "icon": "🚗",
                "title": "Vehicles Detected",
                "message": f"Detected: {summary}. Maintain safe distance."
            })

        # Traffic signs
        sign_labels = {"stop sign", "traffic light"}
        for sign in sign_labels:
            if sign in detected:
                conf = max(detected[sign])
                alerts.append({
                    "level": "warning",
                    "icon": "🚦",
                    "title": f"{sign.title()} Detected",
                    "message": f"{sign.title()} in scene (confidence: {conf:.0%}). Comply with signal."
                })
    else:
        alerts.append({
            "level": "info",
            "icon": "ℹ️",
            "title": "No Objects Detected",
            "message": "YOLO found no recognisable objects in the dehazed frame."
        })

    # ── Night / Low-light alert ───────────────────────────────────────────────
    brightness = float(np.mean(gray_orig))
    if brightness < 50:
        alerts.append({
            "level": "warning",
            "icon": "🌙",
            "title": "Low-Light / Night Conditions",
            "message": (
                f"Average brightness is {brightness:.1f}/255. "
                "Enable headlights and exercise increased caution."
            )
        })

    return alerts


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    # ── Validate file ─────────────────────────────────────────────────────────
    if 'image' not in request.files:
        return render_template('index.html', error="No file uploaded.")

    file = request.files['image']
    if file.filename == '':
        return render_template('index.html', error="No file selected.")
    if not allowed_file(file.filename):
        return render_template('index.html', error="Unsupported file type.")

    # ── Save original ─────────────────────────────────────────────────────────
    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    image = cv2.imread(path)
    if image is None:
        return render_template('index.html', error="Could not read image. Is it a valid image file?")

    name, ext = os.path.splitext(path)

    # ── 1. Dehazing ───────────────────────────────────────────────────────────
    t0 = time.time()
    dehazed = dehaze_image(image)
    dehazed_path = f"{name}_dehazed{ext}"
    cv2.imwrite(dehazed_path, dehazed)
    dehaze_ms = int((time.time() - t0) * 1000)

    # ── 2. Lane detection ────────────────────────────────────────────────────
    t1 = time.time()
    lane_image = detect_lanes(dehazed)
    lane_ms = int((time.time() - t1) * 1000)

    # ── 3. YOLO detection ────────────────────────────────────────────────────
    t2 = time.time()
    results = model(dehazed, verbose=False)
    yolo_ms = int((time.time() - t2) * 1000)

    yolo_img = results[0].plot()

    # ── 4. Merge: lane overlay onto YOLO output ───────────────────────────────
    # Extract only the lane markings (non-black pixels from lane_image diff)
    lane_mask = cv2.absdiff(lane_image, dehazed)
    lane_only = np.zeros_like(dehazed)
    lane_only[np.any(lane_mask > 10, axis=2)] = lane_image[np.any(lane_mask > 10, axis=2)]

    # Blend lanes onto yolo_img at reduced opacity
    final_output = cv2.addWeighted(yolo_img, 1.0, lane_only, 0.7, 0)

    final_path = f"{name}_final{ext}"
    cv2.imwrite(final_path, final_output)

    # ── 5. System alerts ──────────────────────────────────────────────────────
    alerts = generate_system_alerts(image, dehazed, results)

    timing = {
        "dehaze_ms": dehaze_ms,
        "lane_ms":   lane_ms,
        "yolo_ms":   yolo_ms,
        "total_ms":  dehaze_ms + lane_ms + yolo_ms,
    }

    return render_template(
        'index.html',
        original=path,
        dehazed=dehazed_path,
        output=final_path,
        alerts=alerts,
        timing=timing,
    )


if __name__ == "__main__":
    app.run(debug=True)
