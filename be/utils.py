import numpy as np
import librosa
from skimage import color
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import numpy
from PIL import Image
import tensorflow as tf

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import close

matplotlib.use('agg')

def create_chunks(wav_data):
    audio_data, sample_rate = librosa.load(wav_data, offset=0, sr=None)

    chunk_duration = 10
    chunk_samples = int(chunk_duration * sample_rate)
    num_chunks = len(audio_data) // chunk_samples
    audio_chunks = []

    # Iterate over the chunks and slice the audio data
    for i in range(num_chunks):
        start = i * chunk_samples
        end = (i + 1) * chunk_samples
        chunk = audio_data[start:end]
        audio_chunks.append(chunk)

    return audio_chunks, sample_rate

    # # Open the WAV file using soundfile library
    # audio, sample_rate = sf.read(wav_data)
    
    # # Calculate the duration of each 10-second part
    # duration = 10  # Duration in seconds
    # part_size = int(duration * sample_rate)
    
    # # Split the audio into 10-second parts
    # num_parts = len(audio) // part_size
    # audio_parts = np.array_split(audio[:num_parts * part_size], num_parts)

    # return audio_parts

def get_mfcc(y, sr):
    mfcc = np.array(librosa.feature.mfcc(y=y, sr=sr))
    return mfcc


def get_melspectrogram(y, sr):
    melspectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
    #print(melspectrogram.shape)

    fig, ax = plt.subplots()
    S_dB = librosa.power_to_db(melspectrogram, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, ax=ax)
    ax.axis('off')
    # To remove the huge white borders
    ax.margins(0)
    
    fig.tight_layout(pad=0)

    # plt.show()

    im = numpy.array(Image.frombytes('RGB', fig.canvas.get_width_height(), fig.canvas.tostring_rgb()))
    close()
    #print(im.shape)

    return im, melspectrogram

def get_chroma_vector(y, sr):
    chroma = np.array(librosa.feature.chroma_stft(y=y, sr=sr))
    return chroma

def get_tonnetz(y, sr):
    tonnetz = np.array(librosa.feature.tonnetz(y=y, sr=sr))
    return tonnetz

def get_feature(y, sr):
  # Extracting MFCC feature
    mfcc = get_mfcc(y, sr)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_min = mfcc.min(axis=1)
    mfcc_max = mfcc.max(axis=1)
    mfcc_feature = np.concatenate( (mfcc_mean, mfcc_min, mfcc_max) )

    # Extracting Mel Spectrogram feature
    spectogram_image, melspectrogram = get_melspectrogram(y, sr)
    melspectrogram_mean = color.rgb2gray(spectogram_image).mean(axis=1)
    melspectrogram_min = color.rgb2gray(spectogram_image).min(axis=1)
    melspectrogram_max = color.rgb2gray(spectogram_image).max(axis=1)
    melspectrogram_feature = np.concatenate( (melspectrogram_mean, melspectrogram_min, melspectrogram_max) )

    # Extracting chroma vector feature
    chroma = get_chroma_vector(y, sr)
    chroma_mean = chroma.mean(axis=1)
    chroma_min = chroma.min(axis=1)
    chroma_max = chroma.max(axis=1)
    chroma_feature = np.concatenate( (chroma_mean, chroma_min, chroma_max) )

    # Extracting tonnetz feature
    tntz = get_tonnetz(y, sr)
    tntz_mean = tntz.mean(axis=1)
    tntz_min = tntz.min(axis=1)
    tntz_max = tntz.max(axis=1)
    tntz_feature = np.concatenate( (tntz_mean, tntz_min, tntz_max) )

    feature = np.concatenate( (chroma_feature, melspectrogram_feature, mfcc_feature, tntz_feature) )
    return feature

def load_model():
    return tf.keras.models.load_model('model1.hdf5')


def predict(audio_data, model):
    predictions = []
    for part in audio_data:
        # Predict using your model
        prediction = int(np.rint(model.predict(np.asmatrix(part))))
        predictions.append(prediction)

    return sum(predictions) / len(audio_data) * 100 