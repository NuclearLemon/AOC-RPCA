from matplotlib import pyplot as plt
import os
from utils.data_util import scale_img

plt.rcParams.update({'font.size': 12})


def plot_images(data, shape, sample_list, L_pred, S_pred, rgb=True, save_path=None, save_name=None):
    ncols = len(sample_list)
    fig, axs = plt.subplots(3, ncols, figsize=(12, 7))
    for ax in axs.flatten():
        ax.axis('off')
    for i, (sparsity_i, index_i) in enumerate(sample_list.items()):
        if rgb:
            try:
                data_i = data[:, 3 * index_i:3 * index_i + 3].reshape(shape[0], shape[1], 3)
                background = L_pred[:, 3 * index_i:3 * index_i + 3].reshape(shape[0], shape[1], 3)
                foreground = S_pred[:, 3 * index_i:3 * index_i + 3].reshape(shape[0], shape[1], 3)
                axs[0, i].imshow(data_i)
                axs[1, i].imshow(background)
                axs[2, i].imshow(foreground)
            except Exception as e:
                print(e)
                print(index_i)
        else:
            data_i = data[:, index_i].reshape(shape),
            background = L_pred[:, index_i].reshape(shape)
            foreground = S_pred[:, index_i].reshape(shape)
            axs[0, i].imshow(data_i, cmap='gray')
            axs[1, i].imshow(background, cmap='gray')
            axs[2, i].imshow(foreground, cmap='gray')
        axs[1, i].set_title("L")
        axs[2, i].set_title("S")
        if save_path is not None and save_name is not None:
            plt.imsave(os.path.join(save_path, f"{save_name}_{sparsity_i}_X.png"), scale_img(data_i))
            plt.imsave(os.path.join(save_path, f"{save_name}_{sparsity_i}_L.png"), scale_img(background))
            plt.imsave(os.path.join(save_path, f"{save_name}_{sparsity_i}_S.png"), scale_img(foreground))
    plt.tight_layout()
    plt.show()
