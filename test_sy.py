import os
from time import time
import numpy as np
import torch
from method.aoc_rpca import AOC_RPCA
from utils.sy_dataset import SyDataset
from utils.plot_util import plot_images
from utils.seed_util import set_seed
from utils.train_util import train, test

start = time()
cuda = True
obj = False
rgb = True
train_model = True
beta = False
save = False
data_name = 'chelsea'
device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")
layer = 15
if obj:
    epoch, epoch_print, epoch_resample = 300, 10, 30
else:
    epoch, epoch_print, epoch_resample = 900, 300, 30
global_seed = 42
set_seed(seed=global_seed)
n = 100
n_comp = 1
sparsity = [0.5, 0.3, 0.1]
percent = [0.1, 0.2, 0.7]
dataset = SyDataset(data_name=data_name, num=n, seed=global_seed, sparsity=sparsity, percent=percent, rgb=rgb)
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
if not train_model:
    model.disable_learnable()
model.to(device)
model.print_log()

print(f'Data Prepared, time cost: {time() - start:.2f}s, device: {device}')
dataset.log_dataset_info()
print(f"{model.name()}, Layer: {layer}, Obj: {obj}, Cuda: {cuda}, \nn_comp: {n_comp}")
if train_model:
    train(model=model, layer=layer, data_tensor=data_tensor, epoch=epoch, epoch_resample=epoch_resample,
          epoch_print=epoch_print, obj=obj, L_true_tensor=L_true_tensor, S_true_tensor=S_true_tensor)
if save:
    MODEL_DIR = os.path.join(os.getcwd(), 'model')
    mode_save_path = os.path.join(MODEL_DIR, f"{model.name()}_sy_{layer}.pth")
    torch.save(model.state_dict(), mode_save_path)
res = test(model=model, data_tensor=data_tensor, shape=shape, L_true=dataset.L_true, S_true=dataset.S_true,
           index_map=dataset.get_index_mapping(), rgb=rgb, repeat=20,
           simple_info=False, beta=beta, sparsity_map=dataset.get_index_mapping())
sample_list = dataset.get_visualization_indices(seed=42)
plot_images(data=dataset.data, shape=shape, sample_list=sample_list,
            L_pred=res['L_pred'], S_pred=res['S_pred'], rgb=rgb, save_path=None,
            save_name=f"{data_name}_{model.name()}_{obj}")
