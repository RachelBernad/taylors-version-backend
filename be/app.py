from flask import Flask, request, send_file, Response
from flask_cors import CORS
import io
import numpy as np
from discriminator.model import load_model, predict
from discriminator.utils import create_chunks, get_feature
from generator.extract import get_random_wav_file

app = Flask(__name__)
CORS(app)

@app.route('/classify', methods=['POST'])
def classify_wav():
    if 'wav' not in request.files:
        return "No WAV file provided.", 400
    
    wav_file = request.files['wav']
    
    # Create an in-memory file-like object
    wav_data = io.BytesIO()
    
    # Read the streamed audio data into the in-memory object
    wav_file.save(wav_data)
    wav_data.seek(0)
    
    # Load your prediction model
    model = load_model()
    
    audio_chunks, sample_rate = create_chunks(wav_data)
    features = []

    for audio_chunk in audio_chunks:
        features.append(get_feature(audio_chunk, sample_rate))

    prediction = predict(features, model)
    
    # Return the final prediction as a response
    response_data = {
        'prediction': prediction
    }
    
    return response_data

    
    

@app.route('/generate/<int:param>', methods=['GET'])
def generate_wav(param):
    wav_directory = ".\\gan-results\\"
    random_file = get_random_wav_file(wav_directory, param)
    if random_file:
        return send_file(random_file, mimetype="audio/wav")
    else:
        return Response("No WAV files in index found in the directory.", status=404)

if __name__ == '__main__':
    app.run(debug=True)
