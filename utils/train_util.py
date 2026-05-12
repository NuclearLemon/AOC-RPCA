from time import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from utils.method_util import get_recovery_metrics, analyze_beta_by_sparsity, print_analysis_results


def train(model, layer, data_tensor, epoch=200, epoch_resample=20, epoch_print=20,
          obj=False, L_true_tensor=None, S_true_tensor=None, lr=5e-2, info=True):
    if info:
        print(f"Epoch: {epoch}, Epoch resample: {epoch_resample}, Epoch print: {epoch_print}")
    for l_current in range(1, layer + 1):
        time_l = time()
        model.train()
        if l_current > 1:
            model.warm_init_layer(l_current)
        model.set_trainable_last_layer(l_current)
        model.empty_cache()

        trainable_params = model.get_trainable_params(l=l_current - 1, lr=lr)
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.99), weight_decay=0)

        for e in range(epoch):
            start = time()
            optimizer.zero_grad()
            loss_info = True if info and e == 0 else False
            if obj and L_true_tensor is not None and S_true_tensor is not None:
                L_loss_list = model(data_tensor, L_true=L_true_tensor, S_true=S_true_tensor,
                                    last_layer=l_current, loss_info=loss_info)
            else:
                L_loss_list = model(data_tensor, last_layer=l_current, loss_info=loss_info)
            total_time = time() - start
            train_loss = torch.stack(L_loss_list).sum()
            train_loss.backward()
            optimizer.step()
            time_epoch = time() - start

            if (e + 1) % epoch_resample == 0:
                model.empty_cache()

            if info and epoch_print is not None and (e + 1) % epoch_print == 0:
                print(f'L{l_current} Epoch[{e + 1}/{epoch}], loss: {train_loss.item():.2e} Time: {total_time:.2f}s'
                      f'({model.A_time:.2f}s, {model.E_time:.2f}s), {time_epoch:.2f}s')
        if info:
            print(f"Layer {l_current} trained, time cost: {time() - time_l:.3f}s")
            # model.print_denoiser_alpha(l_current - 1)


def test(model, data_tensor, shape, L_true=None, S_true=None, index_map=None,
         rgb=True, repeat=1, simple_info=False, beta=False, sparsity_map=None):
    print(f"Model {model.name()} testing, repeat: {repeat}, simple info: {simple_info}")
    model.eval()
    df_L_list, df_S_list = [], []
    beta_list, time_list = [], []
    for _ in tqdm(range(repeat)):
        start = time()
        if beta:
            L_list, S_list, beta_list = model(data_tensor, model_eval=True, ret_beta=beta)
        else:
            L_list, S_list = model(data_tensor, model_eval=True)
        time_list.append(time() - start)
        L_pred, S_pred = L_list[-1].cpu().detach().numpy(), S_list[-1].cpu().detach().numpy()
        L_true_norm, S_true_norm = np.linalg.norm(L_true, 'fro'), np.linalg.norm(S_true, 'fro')
        for i in range(model.layer):
            l_norm_loss = np.linalg.norm(L_list[i].cpu().detach().numpy() - L_true,
                                         ord="fro") ** 2 / L_true_norm ** 2
            s_norm_loss = np.linalg.norm(S_list[i].cpu().detach().numpy() - S_true,
                                         ord="fro") ** 2 / S_true_norm ** 2
            l_loss = 0.5 * (l_norm_loss + s_norm_loss)
            if not simple_info:
                print(f"layer {i + 1}: {l_loss:.2e} [L({l_norm_loss:.2e}), S({s_norm_loss:.2e})]")
            if beta and sparsity_map is not None:
                beta_i = beta_list[i]
                result_dict = analyze_beta_by_sparsity(beta_list=beta_i, labels_dict=sparsity_map, rgb=rgb)
                if not simple_info:
                    print(f"Layer {i + 1}, beta:")
                    print_analysis_results(result_dict=result_dict)
        df_L, df_S = get_recovery_metrics(L_true, S_true, L_pred, S_pred,
                                          index_map=index_map, h=shape[0], w=shape[1], rgb=rgb)
        df_L_list.append(df_L)
        df_S_list.append(df_S)
        if not simple_info:
            print(df_L)
            print(df_S)

    df_L_list_np, df_S_list_np = np.array(df_L_list), np.array(df_S_list)
    L_mean, S_mean = df_L_list_np.mean(axis=0), df_S_list_np.mean(axis=0)

    if repeat == 1:
        L_std, S_std = np.zeros_like(L_mean), np.zeros_like(S_mean)
    else:
        L_std, S_std = df_L_list_np.std(axis=0, ddof=1), df_S_list_np.std(axis=0, ddof=1)

    df_L_mean = pd.DataFrame(L_mean, index=df_L_list[0].index, columns=df_L_list[0].columns)
    df_L_std = pd.DataFrame(L_std, index=df_L_list[0].index, columns=df_L_list[0].columns)
    df_S_mean = pd.DataFrame(S_mean, index=df_S_list[0].index, columns=df_S_list[0].columns)
    df_S_std = pd.DataFrame(S_std, index=df_S_list[0].index, columns=df_S_list[0].columns)

    model.print_log(simple=simple_info)
    print("-" * 50)
    res_mean_std = {
        'L': {'mean': df_L_mean, 'std': df_L_std},
        'S': {'mean': df_S_mean, 'std': df_S_std}
    }

    def format_mean_std_simple(mean_df, std_df):
        formatted_df = mean_df.copy()
        for col in mean_df.columns:
            if col in ["MSE", "NRMSE"]:
                formatted_df[col] = [f"{mean:.2e}±{std:.2f}"
                                     for mean, std in zip(mean_df[col], std_df[col])]
            else:
                formatted_df[col] = [f"{mean:.2f}±{std:.2f}"
                                     for mean, std in zip(mean_df[col], std_df[col])]
        return formatted_df

    L_formatted = format_mean_std_simple(res_mean_std['L']['mean'], res_mean_std['L']['std'])
    S_formatted = format_mean_std_simple(res_mean_std['S']['mean'], res_mean_std['S']['std'])

    print("=== L Metrics (Mean ± Std) ===")
    print(L_formatted)
    print("=== S Metrics (Mean ± Std) ===")
    print(S_formatted)

    L_list, S_list = model(data_tensor, model_eval=True)
    res_ret = {
        'L_pred': L_list[-1].cpu().detach().numpy(),
        'S_pred': S_list[-1].cpu().detach().numpy(),
        'L_mean': df_L_mean,
        'S_mean': df_S_mean,
        'L_df': L_formatted,
        'S_df': S_formatted,
        'time_list': time_list,
    }

    return res_ret
