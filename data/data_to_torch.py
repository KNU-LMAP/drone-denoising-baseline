import torch
import numpy as np

from torch.utils.data import Dataset
from scipy.io import wavfile
from pathlib import Path
from tqdm import tqdm

from data.wavform import wavform_to_stft
from src.sound_mix import mix_noise_signal, crop_noise, crop_signal
from src.distance import TransmitWave, get_peak_index

class dataset(Dataset):

    def __init__(
        self,
        seed,
        split,
        data_type,
        threshold,
        cut_length,
        file_path,
        noise_data,
        transmit_path,
        target_snr,
        background_ratio,
        **config,
    ):
        self.data = []
        self.file_path = []
        self.seed = seed
        self.split = split
        self.background_ratio = background_ratio
        self.cut_length = cut_length
        self.data_type = data_type
        self.config = config

        TransmitWave(transmit_path)
        rng = np.random.default_rng(seed)

        files = sorted(file_path)
    
        for file in tqdm(files, desc=f"{self.split.capitalize()} Dataset Processing", unit="file"):

            sample_rate, signal = wavfile.read(file)

            if self.split == "test":
                noise_path, noise = noise_data.select(mode="test")
            else:
                noise_path, noise = noise_data.select()

            # crop signal/noise
            index = get_peak_index(signal[:, 2], threshold)

            # get signal ,noise
            signal = crop_signal(audio = signal, peak = index[0], length = 241664)
            noise = crop_noise(audio = noise, length = 241664)

            t1_audio = signal[:,0]
            t2_audio = signal[:,1]
            # c_audio = signal[:,2] 

            # avg_dist = calculate_distance(sample_rate, threshold, t1_audio, t2_audio, c_audio)

            ch1_mix, ch2_mix = mix_noise_signal(target_snr, signal, noise)

            ch1_index = get_peak_index(t1_audio, threshold)
            ch2_index = get_peak_index(t2_audio, threshold)

            # cut audio
            num = int(rng.integers(0, 2**32)) # float32
            cut_audio_ch1, _ = self.cut_audio(seed = num, audio = ch1_mix, index = ch1_index)
            cut_audio_ch2, _ = self.cut_audio(seed = num, audio = ch2_mix, index = ch2_index)
            cut_audio_ch1_clean, _ = self.cut_audio(seed = num, audio = t1_audio, index = ch1_index)
            cut_audio_ch2_clean, _ = self.cut_audio(seed = num, audio = t2_audio, index = ch2_index)

            # cut background
            num = int(rng.integers(0, 2**32))
            cut_audio_ch1 += self.cut_background(seed = num, audio = ch1_mix, index = ch1_index)
            cut_audio_ch2 += self.cut_background(seed = num, audio = ch2_mix, index = ch2_index)
            cut_audio_ch1_clean += self.cut_background(seed = num, audio = t1_audio, index = ch1_index)
            cut_audio_ch2_clean += self.cut_background(seed = num, audio = t2_audio, index = ch2_index)

            # transform to waveform
            transform_ch1 = self.transform(sample_rate, cut_audio_ch1)
            transform_ch2 = self.transform(sample_rate, cut_audio_ch2)
            transform_ch1_clean = self.transform(sample_rate, cut_audio_ch1_clean)
            transform_ch2_clean = self.transform(sample_rate, cut_audio_ch2_clean)

            # storage by index
            for audio, target in zip(transform_ch1, transform_ch1_clean):
                self.data.append({"audio": audio, "target": target})

            for audio, target in zip(transform_ch2, transform_ch2_clean):
                self.data.append({"audio": audio, "target": target})

            # save file path
            self.file_path.append((file, noise_path))

        print(f"{self.split.capitalize()} Dataset: {len(self.data)} samples")

    def transform(self, sample_rate, audio):

        # numpy -> torch
        audio = torch.as_tensor(np.asarray(audio), dtype = torch.float32)
        
        if self.data_type == "stft":
            data, _ = wavform_to_stft(
                waveform = audio,
                sample_rate = sample_rate,
                **self.config,
            )

            data = data.unsqueeze(1)

        elif self.data_type == "wavform":
            data = audio
        else:
            raise ValueError("feature type is None") 

        return data

    def cut_audio(self, seed, audio, index):

        rng = np.random.default_rng(seed)
        crop_audio = []
        cut_index = []

        crop_size = self.cut_length
        pulse_size = len(TransmitWave.get_wave())
        margin = 8

        for peak in index:

            offset = rng.integers(margin, crop_size - pulse_size - margin + 1)

            start = int(peak) - offset
            end = start + crop_size

            cropped = audio[start:end]

            cut_index.append(int(peak) - start) # position based on crop size
            crop_audio.append(cropped)

        return crop_audio, cut_index

    def cut_background(self, seed, audio, index):

        rng = np.random.default_rng(seed)
        crop_audio = []

        crop_size = self.cut_length
        background_size = 140000

        count = round(len(index) * self.background_ratio)

        for i in range(count):

            start = rng.integers(0, background_size - crop_size + 1)
            end = start + crop_size

            cropped = audio[start:end]

            crop_audio.append(cropped)

        return crop_audio 

    def get_paths(self):
        return self.file_path

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        return (
            sample["audio"],
            sample["target"]
            )
