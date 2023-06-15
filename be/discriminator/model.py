import tensorflow as tf
import numpy as np

def load_model():
    return tf.keras.models.load_model('model1.hdf5')


def predict(audio_data, model):
    predictions = []
    for part in audio_data:
        # Predict using your model
        prediction = int(np.rint(model.predict(np.asmatrix(part))))
        predictions.append(prediction)

    return sum(predictions) / len(audio_data) * 100 