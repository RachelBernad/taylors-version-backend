from flask import Flask, request, Response
import io
import numpy as np
from discriminator.model import load_model, predict
from discriminator.utils import create_chunks, get_feature


app = Flask(__name__)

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

    
    

# @app.route('/generate', methods=['GET'])
# def generate_wav():
#     raise NotImplemented
    
    # # For example, you can save the processed audio data to a new in-memory file-like object
    # translated_wav_data = io.BytesIO()
    # translated_wav_data.write(wav_data.getvalue())  # Just an example, modify this according to your processing
    
    # # Set the appropriate headers for the response
    # headers = {
    #     'Content-Disposition': 'attachment; filename=translated.wav',
    #     'Content-Type': 'audio/wav'
    # }
    
    # # Return the processed audio data as a response with appropriate headers
    # return Response(translated_wav_data.getvalue(), headers=headers, status=200)

if __name__ == '__main__':
    app.run(debug=True)
