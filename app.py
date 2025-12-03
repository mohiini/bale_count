import os
from flask import Flask, render_template, Response, request, redirect, url_for
from werkzeug.utils import secure_filename
from bales_detector import BaleDetectionProcessor

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_EXTENSIONS_IMG = {'png', 'jpg', 'jpeg', 'bmp'}
ALLOWED_EXTENSIONS_VID = {'mp4', 'avi', 'mov', 'mkv'}
MODEL_PATH = "data/bale_detect_robust_aug/weights/best.pt"

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

detector = BaleDetectionProcessor(model_path=MODEL_PATH)

def is_allowed(filename, extension_set):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in extension_set

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            if is_allowed(filename, ALLOWED_EXTENSIONS_IMG):
                result_filename = f"result_{filename}"
                result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
                
                count = detector.process_single_image(file_path, result_path)
                
                return render_template('result.html', image_file=result_filename, bale_count=count)

            elif is_allowed(filename, ALLOWED_EXTENSIONS_VID):
                return redirect(url_for('video_feed', filename=filename))
            
            else:
                return "Unsupported file type", 400

    return render_template('index.html')

@app.route('/video_feed/<filename>')
def video_feed(filename):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return Response(detector.generate_frames(video_source=file_path), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/webcam_feed')
def webcam_feed():
    return Response(detector.generate_frames(video_source=0), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)