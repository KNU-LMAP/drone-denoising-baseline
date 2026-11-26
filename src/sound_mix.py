import torch
import random
import numpy as np

from torch.utils.data import random_split
from scipy.io import wavfile
from pathlib import Path

class NoiseData:
    def __init__(self, file_paths, set_ratio, seed):
        self.index_test = 0
        self.index_other = 0
        self.noise_data = {}

        files = sorted(Path(file_paths).rglob("*.wav"))

        self.file_paths_other, self.file_paths_test = random_split(
            files,
            set_ratio,
            generator=torch.Generator().manual_seed(seed)
        )

        # Load noise data into memory
        for path in files:
            self.noise_data[path] = wavfile.read(path)

    def select(self, mode = None):

        if mode == "test":
            path = self.file_paths_test[self.index_test]

            self.index_test = (self.index_test + 1) % len(self.file_paths_test)

        else:
            path = self.file_paths_other[self.index_other]

            self.index_other = (self.index_other + 1) % len(self.file_paths_other)

        _, sound = self.noise_data[path]

        return path, sound

def crop_signal(audio, peak, length):

        start = int(peak) - 150000
        end = start + length

        cropped = audio[start:end]

        return cropped

def crop_noise(audio, length):

        cropped = audio[:150000]
        cropped = np.concatenate((cropped, cropped), axis=0)
        cropped = cropped[:length]

        return cropped

def cut_noise(sample_count, noise):

    # cut noise file
    noise = noise[:sample_count].astype(np.float64)

    # split channel
    noise_ch1 = noise[:, 0]
    noise_ch2 = noise[:, 1]

    return noise_ch1, noise_ch2

def mix_noise_signal(target_snr, signal, noise):

    # check length
    sample_count = len(signal)

    # get noise file
    noise_ch1, noise_ch2 = cut_noise(sample_count, noise) 
     
    # split channel
    ch1 = signal[:, 0]
    ch2 = signal[:, 1]

    # transfrom data tpye
    ch1 = ch1.astype(np.float64)
    ch2 = ch2.astype(np.float64)

    # RMS calculation
    signal_ch1_rms = np.sqrt(np.mean(ch1 ** 2))
    signal_ch2_rms = np.sqrt(np.mean(ch2 ** 2))

    noise_ch1_rms = np.sqrt(np.mean(noise_ch1 ** 2))
    noise_ch2_rms = np.sqrt(np.mean(noise_ch2 ** 2))

    # alpha calculation
    ch1_alpha = (signal_ch1_rms / noise_ch1_rms) * 10 ** (-target_snr / 20)
    ch2_alpha = (signal_ch2_rms / noise_ch2_rms) * 10 ** (-target_snr / 20)

    # mix noise/signal
    ch1_mix = ch1 + (ch1_alpha * noise_ch1)
    ch2_mix = ch2 + (ch2_alpha * noise_ch2)

    return ch1_mix, ch2_mix 