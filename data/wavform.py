import torch

def wavform_to_stft(
            n_fft: int,
            hop_length: int,
            win_length: int,
            waveform: torch.Tensor,
            sample_rate: int = 250000,
            **kwargs,
            ):

    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=False,
        normalized=False,
        window=torch.hamming_window(win_length, device=waveform.device),
        return_complex=True,
    )
    
    mag_stft = torch.abs(stft)
    phase = torch.angle(stft)

    return mag_stft, phase

def stft_to_wavform(
        n_fft: int,
        hop_length: int,
        win_length: int,
        mag_stft: torch.Tensor,
        phase: torch.Tensor,
        length: int,
        sample_rate: int = 250000,
        **kwargs,
        ):

    # Reconstruct complex STFT
    stft = torch.polar(mag_stft, phase)

    # Inverse STFT
    waveform = torch.istft(
        stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=False,
        normalized=False,
        window=torch.hamming_window(win_length, device=stft.device),
        length=length,
    )

    return waveform