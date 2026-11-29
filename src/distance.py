import numpy as np

from scipy.io import wavfile
from numpy.lib.stride_tricks import sliding_window_view

from scipy.signal import correlate, find_peaks

class TransmitWave:
    wave = None

    def __init__(self, file_path):
        _, sound = wavfile.read(file_path)
        TransmitWave.wave = sound.astype(np.float64)

    @classmethod
    def get_wave(cls):
        return cls.wave

def get_peak_index(audio, window, guard_cell, gamma):
    """
    This function is based on the matched filtering and detection method
    described in Sangwook Park (2026),
    "A Study on Ultrasonic Call Robust to Drone Noise."
    """

    peaks = []

    # overflow prevention
    audio = np.asarray(audio, dtype=np.float64)

    send = TransmitWave.get_wave()

    # make index (cosine similarity)
    index = correlate(audio, send, mode="valid", method="fft")

    # normalization
    send_norm = np.linalg.norm(send)
    audio_energy = np.convolve(audio ** 2, np.ones(len(send)), mode="valid")
    audio_norm = np.sqrt(np.maximum(audio_energy, 0))

    index = index / np.maximum(send_norm * audio_norm, 1e-12)

    # absolute NCC for background estimation
    abs_index = np.abs(index)

    # calculate cut index, train length
    half = window // 2
    train_length = half - guard_cell

    # find local peaks
    candidates, _ = find_peaks(index)

    # CA-CFAR algorithm
    for k in candidates:

        if k < half or k >= len(index) - half:
            continue

        win = abs_index[k - half:k + half + 1]

        # calculate noise average
        noise_avg = (win[:train_length].sum() + win[half + guard_cell + 1:].sum()) / (2 * train_length)

        # CUT
        cut = index[k]

        # get threshold
        threshold = gamma * noise_avg

        # save peak index 
        if cut > threshold:
            peaks.append(int(k))

    return peaks

def get_corr_index(audio, ch3_peaks, threshold=0.335): # 0.335 empirically determined

    peaks = []

    # overflow prevention
    audio = np.asarray(audio, dtype=np.float64)

    send = TransmitWave.get_wave()

    # make index (cosine similarity)
    index = correlate(audio, send, mode="valid", method="fft")

    # Normalization
    send_norm = np.linalg.norm(send)
    audio_energy = np.convolve(audio ** 2, np.ones(len(send)), mode="valid")
    audio_norm = np.sqrt(np.maximum(audio_energy, 0))

    index = index / np.maximum(send_norm * audio_norm, 1e-12)

    # find candidates
    candidates, _ = find_peaks(index, height=threshold)

    # boundary check
    candidates = candidates[(candidates >= 32) & (candidates < len(index) - 32)]

    # Ch3-based first peak detection
    for k in range(12): # defined by the dataset structure

        start = max(32, int(ch3_peaks[k]) + 1)
        end = min(len(index) - 32, int(ch3_peaks[k + 1]))

        valid_peaks = candidates[(candidates >= start) & (candidates < end)]

        if len(valid_peaks) > 0:
            peaks.append(int(valid_peaks[0]))
        else:
            peaks.append(-1)

    return peaks

def get_ch3_index(audio, threshold=0.35): # 0.35 empirically determined

    # overflow prevention
    audio = np.asarray(audio, dtype=np.float64)

    send = TransmitWave.get_wave()

    # make index (Cosine Similarity)
    index = correlate(audio, send, mode="valid", method="fft")

    # normalization
    send_norm = np.linalg.norm(send)
    audio_energy = np.convolve(audio ** 2, np.ones(len(send)), mode="valid")
    audio_norm = np.sqrt(np.maximum(audio_energy, 0))

    index = index / np.maximum(send_norm * audio_norm, 1e-12)

    # find transmission peaks
    peaks, _ = find_peaks(np.abs(index), height=threshold, distance=4000)

    return peaks[:13] # required to define 12 detection intervals
        
def get_distance(target, criteria, sample_rate):

    sound_speed = 340  # m/s
    time = (np.asarray(target) - np.asarray(criteria)) / sample_rate
    
    distance = np.sqrt((sound_speed * time) ** 2 - 0.05 ** 2) # microphone - speaker: 5 cm

    return distance # unit : meters
