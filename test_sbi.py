import gc
import os
from time import time
import numpy as np
import pandas as pd
import torch
from method.aoc_rpca import AOC_RPCA
from utils.data_util import bounded_shape, resize_rpca_matrix
from utils.method_util import background_metrics_matrix, get_recovery_metrics_L
from utils.sbi import SBI
from utils.seed_util import set_seed
from utils.train_util import train


start = time()

global_seed = 1
set_seed(seed=global_seed)

cuda = True
rgb = True

n = 100
n_comp = 1
layer = 15
epoch = 1000
epoch_print = 500
epoch_resample = 40
lr = 5e-2
max_side = 160

sbi_root = os.path.join(os.getcwd(), "data")
data_list = ["IBMtest2"]
# data_list = ["CAVIAR1", "HumanBody2", "IBMtest2"]

seed_dict = {
    "CAVIAR1": 1,
    "HumanBody2": 1,
    "IBMtest2": 1,
}

param_dict = {
    "CAVIAR1": {
        "ConfigID": "bl_0p1_bh_0p5_sim_0p2",
        "beta_l": 0.1,
        "beta_h": 0.5,
        "sim_thresh": 0.2,
        "layer": 15,
    },
    "HumanBody2": {
        "ConfigID": "bl_0p1_bh_0p5_sim_0p3",
        "beta_l": 0.05,
        "beta_h": 0.5,
        "sim_thresh": 0.1,
        "layer": 30,
    },
    "IBMtest2": {
        "ConfigID": "bl_0p1_bh_0p5_sim_0p3",
        "beta_l": 0.1,
        "beta_h": 0.5,
        "sim_thresh": 0.3,
        "layer": 30,
    },
}

method_name = "AOC_RPCA"
basic_metrics_column = ["Basic-MSE", "Basic-NRMSE", "Basic-PSNR", "Basic-SSIM"]
sbi_metrics_column = ["AGE", "pEPs", "pCEPs", "MS-SSIM", "PSNR"]

if rgb:
    n_comp *= 3

device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")

sbi = SBI(sbi_root)
all_summary_rows = []

for data_i in data_list:
    print("-" * 80)
    print(f"Dataset: {data_i}")

    seed_i = seed_dict.get(data_i, global_seed)
    params = param_dict[data_i]
    layer_i = int(params.get("layer", layer))

    data, L_true, shape = sbi.load(
        mode="random",
        name=data_i,
        rgb=rgb,
        seed=seed_i,
        n=n,
        shuffle=False,
        normalize=True,
    )

    old_shape = shape
    new_shape = bounded_shape(shape, max_side)
    if new_shape != shape:
        data = resize_rpca_matrix(data, shape, new_shape, rgb)
        L_true = resize_rpca_matrix(L_true, shape, new_shape, rgb)
        shape = new_shape
        print(f"Downsampled from {old_shape} to {shape}")

    frame_num = data.shape[1] // 3 if rgb else data.shape[1]
    print(f"Data shape: {shape}, matrix shape: {data.shape}, frames: {frame_num}")
    print(f"Config: {params}")

    set_seed(seed=seed_i)
    data_tensor = torch.from_numpy(data).to(device=device, dtype=torch.float32)

    model = AOC_RPCA(
        layer_i,
        n_comp,
        data.shape[1],
        device=device,
        ths=np.max(np.abs(data)),
        c=4,
        self_att=True,
        restrict_channel=3 if rgb else 1,
        sim_thresh=params["sim_thresh"],
        beta_l=params["beta_l"],
        beta_h=params["beta_h"],
    )
    model.to(device)
    model.print_log()

    train_start = time()
    train(
        model=model,
        layer=layer_i,
        data_tensor=data_tensor,
        epoch=epoch,
        epoch_resample=epoch_resample,
        epoch_print=epoch_print,
        lr=lr,
    )
    model.eval()
    with torch.no_grad():
        L_list, S_list = model(data_tensor, model_eval=True)
    time_cost = time() - train_start

    L_pred = L_list[-1].cpu().detach().numpy()
    L_true_norm = np.linalg.norm(L_true, "fro")
    l_loss = np.linalg.norm(L_pred - L_true, ord="fro") ** 2 / L_true_norm ** 2

    basic_metric = get_recovery_metrics_L(L_true, L_pred, shape, rgb=rgb)
    sbi_metric = background_metrics_matrix(L_true, L_pred, shape, rgb=rgb)

    print("SBI-style metrics:")
    print(sbi_metric.to_string(index=False))

    all_summary_rows.append(
        [
            data_i,
            method_name,
            params["ConfigID"],
            params["beta_l"],
            params["beta_h"],
            params["sim_thresh"],
            layer_i,
            seed_i,
            frame_num,
            shape[0],
            shape[1],
            time_cost,
            l_loss,
            *basic_metric,
            *sbi_metric.iloc[0].to_list(),
        ]
    )

    del model, data_tensor, L_list, S_list, L_pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

summary_df = pd.DataFrame(
    all_summary_rows,
    columns=[
        "Dataset",
        "Method",
        "ConfigID",
        "beta_l",
        "beta_h",
        "sim_thresh",
        "Layer",
        "Seed",
        "Frames",
        "Height",
        "Width",
        "Time",
        "Loss",
        *basic_metrics_column,
        *sbi_metrics_column,
    ],
)

print("-" * 80)
print("SBI AOC Summary")
show_df = summary_df[["Dataset", "AGE", "pEPs", "pCEPs", "MS-SSIM", "PSNR"]]
print(show_df.to_string(index=False))
print(f"Total time cost: {time() - start:.3f}s")
