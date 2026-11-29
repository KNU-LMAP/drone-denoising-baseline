import torch
import yaml
import os
import csv
import numpy as np
import warnings

from datetime import datetime
from pathlib import Path
from codecarbon import OfflineEmissionsTracker
from torch.utils.data import DataLoader
from scipy.io.wavfile import WavFileWarning

from src.model import Model
from src.results import final_results
from src.sound_mix import NoiseData
from utils.train_engine import train, valid, test
from data.data_to_torch import dataset

warnings.filterwarnings(
    "ignore",
    message=r"Chunk \(non-data\) not understood, skipping it\.",
    category=WavFileWarning
)


def main():

    seed = 42 # global seed
    data_type = "stft" # input data type

    # laod config
    with open("./configs/base_line.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_config = config["train"]
    data_config = config["data"]
    model_config = config["model"]
    stft_config = config["stft_kwargs"]
    path_config = config["paths"]
    eval_config = config["evaluation"]
    cfar_config = config["cfar_kwargs"]

    seed = train_config["seed"]
    batch_size = train_config["batch_size"]
    num_epochs = train_config["epochs"]
    lr = train_config["learning_rate"]

    target_snr_list = data_config["target_snr_list"]
    data_type = data_config["data_type"]


    # laod GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.quantized.engine = 'fbgemm'
    print(torch.backends.quantized.engine)

    # dataset load
    rng = np.random.default_rng(seed)

    # reading a list of wav files
    files = sorted(Path(path_config["data_root"]).expanduser().rglob("*.wav"))

    # random shuffle
    rng.shuffle(files)
    
    train_ratio, val_ratio, _ = data_config["split_ratio"]

    n_train = int(len(files) * train_ratio)
    n_val = int(len(files) * val_ratio)

    # split file list
    train_path = files[:n_train]
    val_path = files[n_train:n_train + n_val]
    test_path = files[n_train + n_val:]

    # load noise data
    noise_data = NoiseData(
        file_paths=Path(path_config["noise_root"]).expanduser(),
        set_ratio=data_config["noise_split_ratio"],
        seed=seed,
    )

    # dataset config
    dataset_config = {
        "seed": seed,
        "data_type": data_type,
        "cut_length": data_config["cut_length"],
        "noise_data": noise_data,
        "transmit_path": Path(path_config["transmit_path"]).expanduser(),
        "target_snr_list": data_config["target_snr_list"],
        "background_ratio": data_config["background_ratio"]
    }

    # loading data into memory
    train_set = dataset(file_path=train_path, split="train", **dataset_config, **stft_config)
    val_set = dataset(file_path=val_path, split="val", **dataset_config, **stft_config)
    test_set = dataset(file_path=test_path, split="test", **dataset_config, **stft_config)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    # Train
    losses = [] # for saving results
    all_results = []

    for run_idx in range(train_config["runs"]):

        # model load
        model = Model(**model_config).to(device)

        # Model information
        if run_idx == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            model_size = sum(p.numel() * p.element_size() for p in model.parameters())
            model_size += sum(b.numel() * b.element_size() for b in model.buffers())
            model_size /= 1024 ** 2

            print("\n" + "=" * 60)
            print("MODEL INFORMATION")
            print("=" * 60)
            print(f"Total Parameters     : {total_params:,}")
            print(f"Trainable Parameters : {trainable_params:,}")
            print(f"Model Size           : {model_size:.4f} MiB")
            print("=" * 60)

        # loss function
        criterion = torch.nn.MSELoss()

        # optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr = lr,
            weight_decay=1e-4
        )

        # scheduler
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(num_epochs * 0.4), int(num_epochs * 0.8)],
            gamma=0.1
        )

        # make log file
        log_path = f'./logs/training_log_run{run_idx}.csv'
        ckpt_dir = './checkpoints'
        exp_dir = './exp'
        os.makedirs('./logs', exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(exp_dir, exist_ok=True)

        if not os.path.exists(log_path):
            with open(log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'train_loss', 'val_loss'])
        
        best_loss = float('inf')

        # tracking on
        os.makedirs(os.path.join(exp_dir, "devtest_codecarbon"), exist_ok=True)
        tracker = OfflineEmissionsTracker(
            "DCASE Task 4 SED EXP",
            output_dir=os.path.join(exp_dir, "devtest_codecarbon"),
            log_level="warning",
            country_iso_code="KOR",
        )
        best_ckpt_path = None
        tracker.start()

        # Train
        for epoch in range(num_epochs):
            train_loss = train(model, train_loader, optimizer, criterion, device)
            val_loss= valid(model, val_loader, criterion, device)

            print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
            scheduler.step()

            with open(log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])

            if val_loss < best_loss and epoch >= 10:
                best_loss = val_loss
                time_str = datetime.now().strftime("%m%d_%H%M%S")
                best_ckpt_path = os.path.join(ckpt_dir, f'run{run_idx}_best_{time_str}.pt')

                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_s_state_dict': optimizer.state_dict(),
                    'scheduler_s_state_dict': scheduler.state_dict(),
                    'best_loss': best_loss,
                }
                print(f"[BEST PERFORMANCE MODEL] : {time_str}")
                torch.save(checkpoint, best_ckpt_path)

        # test
        if best_ckpt_path is not None and os.path.exists(best_ckpt_path):
            state = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(state['model_state_dict'])
            print(f"Loaded best checkpoint (epoch={state.get('epoch')}, best_loss={state.get('best_loss'):.4f})")

        test_loss = test(model, test_loader, criterion, device)
        print(f"[TEST] loss={test_loss:.4f}")

        # save evaluation results
        losses.append(test_loss)

        emissions = tracker.stop()
        print(f"[CodeCarbon] Estimated emissions: {emissions} kg CO2eq")

        # final testing
        snr_results = {}

        for target_snr in target_snr_list:

            snr_results[target_snr] = final_results(
                model=model,
                device=device,
                path_list=test_set.get_paths(target_snr),
                target_snr=target_snr,
                data_config=data_config,
                stft_config=stft_config,
                eval_config=eval_config,
                **cfar_config
            )

        all_results.append(snr_results)

        print("\n" + "=" * 60)
        print("DENOISING RESULTS (from TEST SET)")
        print("=" * 60)

        for target_snr, result in snr_results.items():

            print(f"\n[SNR {target_snr:+3d} dB]")

            for mode, metrics in result.items():

                print(f"\n{mode.upper()}")
                print(f"Detection Rate        : {metrics['detection_rate']:.4%}")
                print(f"False Detection Rate  : {metrics['false_detection_rate']:.4%}")
                print(f"Missed Detection Rate : {metrics['missed_detection_rate']:.4%}")
                print(f"F1-score              : {metrics['f1_score']:.4%}")
                print(f"Peak MAE              : {metrics['peak_mae']:.4f} samples")
                print(f"Distance MAE          : {metrics['distance_mae']:.6f} m")

        print("=" * 60)

    # Total results
    print("\n" + "=" * 60)
    print(f"TOTAL RESULTS ({len(all_results)} experiments)")
    print("=" * 60)

    print(f"Test Loss : {np.mean(losses):.6f} ± {np.std(losses):.6f}")

    for target_snr in target_snr_list:

        print(f"\n[SNR {target_snr:+3d} dB]")
        print("-" * 60)

        for mode in ["non_denoising", "denoising"]:

            detection_rates = [r[target_snr][mode]["detection_rate"] for r in all_results]
            false_detection_rates = [r[target_snr][mode]["false_detection_rate"] for r in all_results]
            missed_detection_rates = [r[target_snr][mode]["missed_detection_rate"] for r in all_results]
            f1_scores = [r[target_snr][mode]["f1_score"] for r in all_results]
            peak_maes = [r[target_snr][mode]["peak_mae"] for r in all_results]
            distance_maes = [r[target_snr][mode]["distance_mae"] for r in all_results]

            print(f"\n{mode.upper()}")
            print(f"\n{mode.upper()}")
            print(f"Detection Rate        : {np.nanmean(detection_rates):.4%} ± {np.nanstd(detection_rates):.4%}")
            print(f"False Detection Rate  : {np.nanmean(false_detection_rates):.4%} ± {np.nanstd(false_detection_rates):.4%}")
            print(f"Missed Detection Rate : {np.nanmean(missed_detection_rates):.4%} ± {np.nanstd(missed_detection_rates):.4%}")
            print(f"F1-score              : {np.nanmean(f1_scores):.4%} ± {np.nanstd(f1_scores):.4%}")
            print(f"Peak MAE              : {np.nanmean(peak_maes):.4f} ± {np.nanstd(peak_maes):.4f} samples")
            print(f"Distance MAE          : {np.nanmean(distance_maes):.6f} ± {np.nanstd(distance_maes):.6f} m")

        # Difference (Denoising - Non Denoising)
        print("\nDIFFERENCE")

        for key in snr_results[target_snr]["denoising"]:

            diff = [r[target_snr]["denoising"][key] - r[target_snr]["non_denoising"][key] for r in all_results]
            
            print(f"{key:<24}: {np.nanmean(diff):+.6f} ± {np.nanstd(diff):.6f}")

    print("=" * 60)

if __name__ == "__main__":
    main()
