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

def get_peak_index(audio, gamma):
    """
    This function is based on the matched filtering and detection method
    described in Sangwook Park (2026),
    "A Study on Ultrasonic Call Robust to Drone Noise."
    """

    window = 64
    guard_cell = 8
    peaks = []

    # overflow prevention
    audio = np.asarray(audio, dtype=np.float64)
    
    send = TransmitWave.get_wave() # load transmission tone

    # make index (Cosine Similarity)
    index = correlate(audio, send, mode="valid", method="fft")

    # Normalization
    send_norm = np.linalg.norm(send)
    audio_energy = np.convolve(audio ** 2, np.ones(len(send)), mode="valid")
    audio_norm = np.sqrt(np.maximum(audio_energy, 0))

    index = index / np.maximum(send_norm * audio_norm, 1e-12)
    index = np.abs(index)

    # calculate cut index, train length
    half = window // 2
    train_length = half - guard_cell

    # CA-CFAR Algorithm
    for k, win in enumerate(sliding_window_view(index, window + 1)):

        # Calculate noise average
        noise_avg = (win[:train_length].sum() + win[half + guard_cell + 1:].sum()) / (2 * train_length)

        # CUT
        cut = win[half]

        # get threshold
        threshold = gamma * noise_avg

        if cut > threshold and cut >= 0.30:
            if cut == np.max(win):
                peaks.append(k + half)

    # remove duplicate peaks
    peak_index = np.zeros_like(index)
    peak_index[peaks] = index[peaks]

    peaks, _ = find_peaks(peak_index, distance=4000)

    return peaks.tolist()
        
def get_distance(target, criteria, sample_rate):

    sound_speed = 340  # m/s
    time = (np.asarray(target) - np.asarray(criteria)) / sample_rate
    
    distance = np.sqrt((sound_speed * time) ** 2 - 0.05 ** 2) # microphone - speaker: 5 cm

    return distance # unit : meters

def calculate_distance(sample_rate, threshold, t1_audio, t2_audio, c_audio):

    # get peak index
    t1_peaks = get_peak_index(t1_audio, threshold)
    t2_peaks = get_peak_index(t2_audio, threshold)
    c_peaks = get_peak_index(c_audio, threshold)

    # get peak distance
    t1_distance = get_distance(t1_peaks, c_peaks, sample_rate)
    t2_distance = get_distance(t2_peaks, c_peaks, sample_rate)

    # average
    avg_dist = (t1_distance + t2_distance) / 2

    return avg_dist
