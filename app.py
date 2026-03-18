from __future__ import print_function
import os
import glob
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, send_file
import io
import base64

app = Flask(__name__, static_folder='static')

# PPM dataset root
PPM_DIR = os.path.join('data', 'gtsrb', 'GTSRB', 'Final_Test', 'Images')

# 43 GTSRB class names
CLASS_NAMES = [
    "Speed limit (20km/h)",          # 0
    "Speed limit (30km/h)",          # 1
    "Speed limit (50km/h)",          # 2
    "Speed limit (60km/h)",          # 3
    "Speed limit (70km/h)",          # 4
    "Speed limit (80km/h)",          # 5
    "End of speed limit (80km/h)",   # 6
    "Speed limit (100km/h)",         # 7
    "Speed limit (120km/h)",         # 8
    "No passing",                    # 9
    "No passing (vehicles >3.5t)",   # 10
    "Right-of-way at intersection",  # 11
    "Priority road",                 # 12
    "Yield",                         # 13
    "Stop",                          # 14
    "No vehicles",                   # 15
    "Vehicles >3.5t prohibited",     # 16
    "Do not enter",                  # 17
    "General caution",               # 18
    "Dangerous curve left",          # 19
    "Dangerous curve right",         # 20
    "Double curve",                  # 21
    "Bumpy road",                    # 22
    "Slippery road",                 # 23
    "Road narrows on right",         # 24
    "Road work",                     # 25
    "Traffic signals",               # 26
    "Pedestrians",                   # 27
    "Children crossing",             # 28
    "Bicycles crossing",             # 29
    "Beware of ice/snow",            # 30
    "Wild animals crossing",         # 31
    "End of speed+passing limits",   # 32
    "Turn right ahead",              # 33
    "Turn left ahead",               # 34
    "Ahead only",                    # 35
    "Go straight or right",          # 36
    "Go straight or left",           # 37
    "Keep right",                    # 38
    "Keep left",                     # 39
    "Roundabout mandatory",          # 40
    "End of no passing",             # 41
    "End no passing (>3.5t)",        # 42
]

CLASS_EMOJI = [
    "🚗","🚗","🚗","🚗","🚗","🚗","🚗","🚗","🚗",
    "🚫","🚫","⚠️","⭐","⚠️","🛑","🚫","🚫","🚫",
    "⚠️","⚠️","⚠️","⚠️","⚠️","⚠️","⚠️","🔧","🚦",
    "🚶","👧","🚲","❄️","🦌","✅","➡️","⬅️","⬆️",
    "↗️","↖️","➡️","⬅️","🔄","✅","✅"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

# Import val_transforms dari data.py jika có (bao gồm CLAHE);
# nếu không import được thì fallback về pipeline cơ bản
try:
    from data import val_transforms as data_transforms
except Exception:
    data_transforms = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
    ])

# Flag để predict biết model output là gì
_model_outputs_logits = True   # True = raw logits (new), False = log_softmax (old)

# Cache PPM file list at startup
_ppm_files = []

def build_ppm_cache():
    global _ppm_files
    if os.path.isdir(PPM_DIR):
        _ppm_files = sorted([
            f for f in os.listdir(PPM_DIR) if f.lower().endswith('.ppm')
        ])
        print(f"Found {len(_ppm_files)} PPM files in {PPM_DIR}")
    else:
        print(f"PPM directory not found: {PPM_DIR}")

def find_best_model():
    models = glob.glob("model_*.pth")
    if not models:
        return None
    models.sort(key=lambda x: int(x.replace("model_", "").replace(".pth", "")))
    return models[-1]

def load_model(model_path=None):
    """Load model, tự động phát hiện kiến trúc cũ (Plain CNN / LCN) hoặc mới (Residual+SE)."""
    global model, _model_outputs_logits

    if model_path and os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)

        # Phát hiện kiến trúc dựa vào keys trong state_dict
        keys = list(state_dict.keys())
        is_new_arch = any(k.startswith('block') for k in keys)
        is_old_arch = any(k.startswith('conv1') or k.startswith('gaussian1') for k in keys)

        if is_new_arch:
            # New architecture: ModernResidualConvBlock (đã được train với model.py mới)
            from model import Net
            _model_outputs_logits = True   # raw logits → dùng F.softmax
            print(f"Phát hiện kiến trúc MỚI (Residual+SE-Net): {model_path}")
        elif is_old_arch:
            # Old architecture: Plain CNN + LCN
            from model_baseline import Net
            _model_outputs_logits = False  # log_softmax → dùng torch.exp
            print(f"Phát hiện kiến trúc CŨ (Plain CNN+LCN): {model_path}")
        else:
            # Fallback: thử new arch
            from model import Net
            _model_outputs_logits = True
            print(f"Không xác định kiến trúc, thử new arch: {model_path}")

        model = Net()
        model.load_state_dict(state_dict)
        print(f"Đã load model: {model_path}")
    else:
        # Không có file weights → dùng new arch với weights ngẫu nhiên
        from model import Net
        model = Net()
        _model_outputs_logits = True
        print("Cảnh báo: Không tìm thấy checkpoint. Dùng weights ngẫu nhiên.")

    model.to(device)
    model.eval()

# ---- Routes ----

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/status', methods=['GET'])
def status():
    best = find_best_model()
    return jsonify({
        "model_loaded": model is not None,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "best_model": best,
        "ppm_count": len(_ppm_files),
        "ppm_available": len(_ppm_files) > 0,
    })

@app.route('/api/models', methods=['GET'])
def list_models():
    models = glob.glob("model_*.pth")
    models.sort(key=lambda x: int(x.replace("model_", "").replace(".pth", "")))
    return jsonify({"models": models})

@app.route('/api/load_model', methods=['POST'])
def api_load_model():
    data = request.json
    model_path = data.get('model_path', '')
    try:
        load_model(model_path)
        return jsonify({"success": True, "message": f"Loaded {model_path} on {device}"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/ppm_images', methods=['GET'])
def ppm_images():
    """Return a paginated list of PPM filenames."""
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 40))
    search = request.args.get('search', '').strip().lower()

    filtered = _ppm_files
    if search:
        filtered = [f for f in _ppm_files if search in f.lower()]

    total = len(filtered)
    start = (page - 1) * per_page
    end = start + per_page
    page_files = filtered[start:end]

    return jsonify({
        "files": page_files,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": max(1, (total + per_page - 1) // per_page),
    })

@app.route('/api/ppm_preview/<filename>', methods=['GET'])
def ppm_preview(filename):
    """Serve a PPM file converted to JPEG for browser display."""
    path = os.path.join(PPM_DIR, filename)
    if not os.path.exists(path) or not filename.lower().endswith('.ppm'):
        return "Not found", 404
    try:
        img = Image.open(path).convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=80)
        buf.seek(0)
        return send_file(buf, mimetype='image/jpeg')
    except Exception as e:
        return str(e), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "No model loaded. Please load a model first."}), 400

    img = None

    # Mode 1: PPM filename from dataset
    ppm_filename = request.form.get('ppm_filename', '')
    if ppm_filename:
        path = os.path.join(PPM_DIR, ppm_filename)
        if not os.path.exists(path):
            return jsonify({"error": f"PPM file not found: {ppm_filename}"}), 400
        img = Image.open(path).convert('RGB')

    # Mode 2: Uploaded file
    elif 'file' in request.files:
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        img = Image.open(io.BytesIO(file.read())).convert('RGB')

    else:
        return jsonify({"error": "No image provided"}), 400

    try:
        # Save preview as base64 JPEG
        preview_buf = io.BytesIO()
        img.save(preview_buf, format='JPEG', quality=85)
        preview_b64 = base64.b64encode(preview_buf.getvalue()).decode('utf-8')

        # Preprocess and predict
        tensor = data_transforms(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(tensor)
            # New model: raw logits → softmax
            # Old model: log_softmax → exp
            if _model_outputs_logits:
                probs = F.softmax(output, dim=1)
            else:
                probs = torch.exp(output)
            top5_probs, top5_idx = torch.topk(probs, 5, dim=1)

        top5 = []
        for prob, idx in zip(top5_probs[0].tolist(), top5_idx[0].tolist()):
            top5.append({
                "class_id": idx,
                "class_name": CLASS_NAMES[idx],
                "emoji": CLASS_EMOJI[idx],
                "probability": round(prob * 100, 2)
            })

        return jsonify({
            "success": True,
            "predictions": top5,
            "image_preview": preview_b64,
            "device": str(device)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    build_ppm_cache()
    best_model = find_best_model()
    load_model(best_model)
    print(f"Starting server on http://localhost:5000")
    print(f"Device: {device}")
    app.run(debug=False, host='0.0.0.0', port=5000)
