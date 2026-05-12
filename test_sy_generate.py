import os
from time import time
from method.aoc_rpca import AOC_RPCA
from utils.sy_dataset import SyDataset
from utils.seed_util import set_seed
import numpy as np
import torch
from utils.train_util import test

start = time()
cuda = False
obj = True
rgb = True
save = True
train_model = True
beta = False
data_name = 'chelsea'
device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")
layer = 30
if obj:
    epoch, epoch_print, epoch_resample = 300, 10, 30
else:
    epoch, epoch_print, epoch_resample = 900, 300, 30
global_seed = 42
set_seed(seed=global_seed)
n = 100
n_comp = 1
sy_set = 5  # change this
if sy_set == 1:
    sparsity, percent = [0.5, 0.3, 0.1], [0.1, 0.2, 0.7]
elif sy_set == 2:
    sparsity, percent = [0.4, 0.2, 0.1], [0.1, 0.2, 0.7]
elif sy_set == 3:
    sparsity, percent = [0.5, 0.3, 0.1], [0.2, 0.3, 0.5]
elif sy_set == 4:
    sparsity, percent = [0.4, 0.2, 0.1], [0.2, 0.3, 0.5]
elif sy_set == 5:
    sparsity, percent = [0.6, 0.2, 0.1], [0.2, 0.3, 0.5]
else:
    raise ValueError("Wrong sy set")
dataset = SyDataset(data_name=data_name, num=n, seed=global_seed + 1,
                    sparsity=sparsity, percent=percent, rgb=rgb)
data_norm = np.linalg.norm(dataset.data, 'fro')
shape = dataset.data_o.shape
print(f"Data name: {data_name}, shape: {shape}")
m = shape[0] * shape[1]
data_tensor = torch.from_numpy(dataset.data).to(device=device, dtype=torch.float32)
L_true_tensor = torch.from_numpy(dataset.L_true).to(device=device, dtype=torch.float32)
S_true_tensor = torch.from_numpy(dataset.S_true).to(device=device, dtype=torch.float32)
ths_init = np.max(np.abs(dataset.data))
if rgb:
    n *= 3
    n_comp *= 3
model = AOC_RPCA(layer, n_comp, n, device=device, ths=ths_init, c=4,
                 self_att=True, restrict_channel=3, sim_thresh=0.3, beta_l=0.1, beta_h=0.5)
mode_save_path = os.path.join(os.path.join(os.getcwd(), 'model'), f"{model.name()}_sy_30.pth")
model.to(device)
model.print_log()
model.load_state_dict(torch.load(mode_save_path))
model.eval()
res = test(model=model, data_tensor=data_tensor, shape=shape, L_true=dataset.L_true, S_true=dataset.S_true,
           index_map=dataset.get_index_mapping(), rgb=rgb, repeat=5,
           simple_info=False, beta=beta, sparsity_map=dataset.get_index_mapping())
save_path = r"D:\File\Done\RPCA\res" if save else None
if save:
    res['L_mean'].to_excel(os.path.join(save_path, f'{data_name}_{sy_set}_{model.name()}_{obj}_L.xlsx'),
                           sheet_name='Sheet1', index=False)
    res['S_mean'].to_excel(os.path.join(save_path, f'{data_name}_{sy_set}_{model.name()}_{obj}_S.xlsx'),
                           sheet_name='Sheet1', index=False)
