
import torch
import numpy as np

from scipy.io import wavfile
from tqdm import tqdm

from src.sound_mix import mix_noise_signal, crop_signal, crop_noise
from src.distance import get_peak_index
from src.denoiser import stft_denoise


@torch.no_grad()
def final_results(model, device, path_list, data_config, stft_config, eval_config,):
    model.eval()

    refined_list = list(dict.fromkeys(map(tuple, path_list)))

    target_snr = data_config["target_snr"]
    threshold = data_config["threshold"]

    tolerance = eval_config["peak_tolerance"]

    window_size = eval_config["window_size"]
    slide_hop = eval_config["slide_hop"]  # distance tolerance (m)

    total_true = 0
    total_pred = 0
    total_match = 0
    peak_errors = []

    for clean_path, noise_path in tqdm(refined_list, desc="Final Evaluation"):

        # load original waveform
        sample_rate, signal = wavfile.read(clean_path)
        _, noise = wavfile.read(noise_path)

        # crop signal/noise
        index = get_peak_index(signal[:, 2], threshold)

        signal = crop_signal(audio = signal, peak = index[0], length = 241664)
        noise = crop_noise(audio = noise, length = 241664)

        # noise mixing
        ch1_mix, ch2_mix = mix_noise_signal(target_snr, signal, noise)

        # denoising
        denoising_ch1 = stft_denoise(model=model, device=device, mix_audio=ch1_mix, sample_rate=sample_rate, window_size=window_size, slide_hop=slide_hop,**stft_config)
        denoising_ch2 = stft_denoise(model=model, device=device, mix_audio=ch2_mix, sample_rate=sample_rate, window_size=window_size, slide_hop=slide_hop,**stft_config)

        # pred index
        ch1_pred = get_peak_index(denoising_ch1, threshold)
        ch2_pred = get_peak_index(denoising_ch2, threshold)

        # true index
        ch1_true = get_peak_index(signal[:, 0], threshold)
        ch2_true = get_peak_index(signal[:, 1], threshold)

        for true, pred in [(ch1_true, ch1_pred), (ch2_true, ch2_pred)]:

            total_true += len(true)
            total_pred += len(pred)

            i, j = 0, 0

            while i < len(true) and j < len(pred):

                error = pred[j] - true[i]

                if abs(error) <= tolerance:
                    total_match += 1
                    peak_errors.append(abs(error))
                    i += 1
                    j += 1

                elif error < 0:
                    j += 1

                else:
                    i += 1

    # Evaluation metrics
    detection_rate = total_match / max(1, total_true)
    false_detection_rate = (total_pred - total_match) / max(1, total_pred)
    peak_mae = np.mean(peak_errors) if peak_errors else np.nan

    return detection_rate, false_detection_rate, peak_mae