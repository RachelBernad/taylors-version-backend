import numpy as np
import librosa
from skimage import color
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import numpy
from PIL import Image

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import close

matplotlib.use('agg')

def create_chunks(wav_data):
    audio_data, sample_rate = librosa.load(wav_data, offset=0, sr=None)

    chunk_duration = 10
    chunk_samples = int(chunk_duration * sample_rate)
    num_chunks = len(audio_data) // chunk_samples + 1
    audio_chunks = []

    # Iterate over the chunks and slice the audio data
    for i in range(num_chunks):
        start = i * chunk_samples
        end = (i + 1) * chunk_samples
        chunk = audio_data[start:end]
        audio_chunks.append(chunk)

    return audio_chunks, sample_rate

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