import torch
import numpy as np
import torch.nn.functional as F

from data.wavform import wavform_to_stft, stft_to_wavform

@torch.no_grad()
def stft_denoise(model, device, mix_audio, sample_rate, window_size, slide_hop, **config):
    model.eval()

    # numpy -> torch
    audio = torch.as_tensor(mix_audio, dtype=torch.float32, device=device)

    # initialize
    denoised = np.zeros(len(audio))
    count = np.zeros(len(audio))

    # Sliding window
    for i, cut_audio in enumerate(audio.unfold(0, window_size, slide_hop)):
        
        # transform
        stft, phase = wavform_to_stft(waveform = cut_audio, sample_rate = sample_rate, **config)

        # denoising
        output = model(stft.unsqueeze(0).unsqueeze(0))

        output = output.squeeze(0).squeeze(0)

        # IFFT
        denoise_audio = stft_to_wavform(mag_stft = output, phase = phase, length = window_size, sample_rate = sample_rate, **config)

        # torch -> numpy
        denoise_audio = denoise_audio.detach().cpu().numpy()

        # Overlap-Add
        start = i * slide_hop
        end = start + window_size

        denoised[start:end] += denoise_audio
        count[start:end] += 1

    # Overlap averaging
    denoised /= np.maximum(count, 1)

    return denoised