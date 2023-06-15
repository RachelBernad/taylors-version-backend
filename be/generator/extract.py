import os

def get_random_wav_file(directory, index):
    wavs = [file for file in os.listdir(directory) if file.endswith(".wav")]
    if wavs:
         if 0 <= index < len(wavs):
            return os.path.join(directory, wavs[index])
         else:
             None
    else:
        return None