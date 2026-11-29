import torch
import numpy as np

from scipy.io import wavfile
from tqdm import tqdm

from src.distance import get_peak_index, get_corr_index, get_ch3_index, get_distance
from src.sound_mix import mix_noise_signal, crop_signal, crop_noise
from src.denoiser import stft_denoise


@torch.no_grad()
def final_results(model, device, target_snr, path_list, data_config, stft_config, eval_config, **cfar_config):
    model.eval()

    refined_list = list(dict.fromkeys(map(tuple, path_list)))

    tolerance = eval_config["peak_tolerance"]

    window_size = eval_config["window_size"]
    slide_hop = eval_config["slide_hop"]  # distance tolerance (m)

    total_true = 0
    total_pred = [0, 0]
    total_match = [0, 0]
    peak_errors = [[], []]
    distance_errors = [[], []]

    for clean_path, noise_path in tqdm(refined_list, desc=f"Final Evaluation | SNR {target_snr:+3d} dB", unit="file"):

        # load original waveform
        sample_rate, signal = wavfile.read(clean_path)
        _, noise = wavfile.read(noise_path)

        # get start index (ch3)
        index_ch3 = get_ch3_index(signal[:,2])
        corr_index = index_ch3 - (int(index_ch3[0]) - 150000) # empirically determined

        signal = crop_signal(audio = signal, peak = index_ch3[0], length = 241664)  # empirically determined
        noise = crop_noise(audio = noise, length = 241664) # empirically determined

        # noise mixing
        ch1_mix, ch2_mix = mix_noise_signal(target_snr, signal, noise)

        # denoising
        denoising_ch1 = stft_denoise(model=model, device=device, mix_audio=ch1_mix, sample_rate=sample_rate, window_size=window_size, slide_hop=slide_hop,**stft_config)
        denoising_ch2 = stft_denoise(model=model, device=device, mix_audio=ch2_mix, sample_rate=sample_rate, window_size=window_size, slide_hop=slide_hop,**stft_config)
        
        # non denoising index
        ch1_non = get_peak_index(ch1_mix, **cfar_config)
        ch2_non = get_peak_index(ch2_mix, **cfar_config)

        # pred index
        ch1_pred = get_peak_index(denoising_ch1, **cfar_config)
        ch2_pred = get_peak_index(denoising_ch2, **cfar_config)

        # correct index
        ch1_true = get_corr_index(signal[:, 0], corr_index)
        ch2_true = get_corr_index(signal[:, 1], corr_index)

        total_true += len(ch1_true) + len(ch2_true)

        for k, true, pred in [
            (0, ch1_true, ch1_non),
            (0, ch2_true, ch2_non),
            (1, ch1_true, ch1_pred),
            (1, ch2_true, ch2_pred)
        ]:

            total_pred[k] += len(pred)

            i, j = 0, 0

            while i < len(true) and j < len(pred):

                error = int(pred[j]) - int(true[i])

                if abs(error) <= tolerance:

                    total_match[k] += 1
                    peak_errors[k].append(abs(error))

                    true_distance = get_distance(true[i], corr_index[i], sample_rate)
                    pred_distance = get_distance(pred[j], corr_index[i], sample_rate)

                    distance_errors[k].append(abs(pred_distance - true_distance))

                    i += 1
                    j += 1

                elif error < 0:
                    j += 1

                else:
                    i += 1

    # evaluation metrics
    results = {}

    for k, mode in enumerate(["non_denoising", "denoising"]):

        results[mode] = {
            "detection_rate": total_match[k] / max(1, total_true),
            "false_detection_rate": (total_pred[k] - total_match[k]) / total_pred[k] if total_pred[k] else np.nan,
            "missed_detection_rate": (total_true - total_match[k]) / max(1, total_true),
            "peak_mae": np.mean(peak_errors[k]) if peak_errors[k] else np.nan,
            "distance_mae": np.mean(distance_errors[k]) if distance_errors[k] else np.nan,
            "f1_score": 2 * total_match[k] / max(1, total_true + total_pred[k]),
        }

    return results