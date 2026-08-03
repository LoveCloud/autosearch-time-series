import warnings

#warnings.filterwarnings("ignore")


import random
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import torch

from data_preparation import convert_tsf_to_multivariate_or_standard_format

def choose_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


DEVICE = choose_device()
HORIZON = 36
HISTORY = 24
df = convert_tsf_to_multivariate_or_standard_format('data/tourism_monthly_dataset.tsf', format="standard")
print(df.value_counts("id").value_counts())
print(df.head())
df.loc[df['id']==10, 'value'].plot()
# plt.show()

train_df = []
val_df = []
test_df = []
test_targets = []
for current_id in df["id"].unique():
    current_df = df[df["id"] == current_id]
    train_df.append(current_df.iloc[:-2 * HORIZON])
    val_df.append(current_df.iloc[-2 * HORIZON - HISTORY : -HORIZON])
    test_df.append(current_df.iloc[-HORIZON - HISTORY:-HORIZON])
    test_targets.append(current_df.iloc[-HORIZON:])
train_df = pd.concat(train_df)
val_df = pd.concat(val_df)
test_df = pd.concat(test_df)
test_targets = pd.concat(test_targets)

print(f"Train shape: {train_df.shape}")
print(f"Val shape: {val_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Test targets shape: {test_targets.shape}")

print(f"Number of series in train set: {train_df['id'].nunique()}")
print(f"Number of series in val set: {val_df['id'].nunique()}")
print(f"Number of series in test set: {test_df['id'].nunique()}")
print(f"Number of series in test targets set: {test_targets['id'].nunique()}")


############## todo  Moirai-MoE moirai-moe-1.0-R-small #############

from tqdm import tqdm
from uni2ts.eval_util.plot import plot_single, plot_next_multi
from uni2ts.model.moirai.forecast import MoiraiForecast, MoiraiModule
from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
from einops import rearrange

seed_everything()

MAX_LEN = 300
model = MoiraiMoEForecast(
    module=MoiraiMoEModule.from_pretrained(f"C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"),
    prediction_length=HORIZON,
    context_length=MAX_LEN,
    patch_size=16,
    num_samples=100,
    target_dim=1,
    feat_dynamic_real_dim=0,
    past_feat_dynamic_real_dim=0, )

test_preds = test_targets.copy()
test_preds.loc[:, 'value'] = 0
for current_id in tqdm(test_targets['id'].unique()):
    current_df = df[df["id"] == current_id]
    context = current_df.iloc[:-1 * HORIZON]
    context = context["value"].to_numpy().astype(float)[:MAX_LEN]
    context_ = np.zeros(MAX_LEN)

    context_[-len(context):] = context
    past_target = rearrange(torch.as_tensor(context_, dtype=torch.float32), "t -> 1 t 1")
    past_observed_target = torch.ones_like(past_target, dtype=torch.bool)
    past_observed_target[:-len(context)] = 0
    past_is_pad = torch.zeros_like(past_target, dtype=torch.bool).squeeze(-1)
    past_is_pad[:-len(context)] = 1

    forecast = model(
        past_target=past_target,
        past_observed_target=past_observed_target,
        past_is_pad=past_is_pad,
    )
    pred = np.median(forecast[0], axis=0).flatten()

    test_preds.loc[test_preds["id"] == current_id, 'value'] = pred.flatten().astype(float)

random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)

print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
print(
    f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")

for _id in random_ids:
    all_series = df[df.id == _id]
    all_series = all_series.iloc[:-HORIZON - HISTORY, :]
    all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
    feats = test_df[test_df.id == _id]
    targets = test_targets[test_targets.id == _id]
    preds = test_preds[test_preds.id == _id]

    mae = mean_absolute_error(targets['value'], preds['value'])
    print(_id, mae)
    plt.plot(all_series['value'].tolist(), c='k', label='train')
    plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
    plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
             label='true')
    plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
    plt.title(f'id {_id}, mae: {mae}')
    plt.legend()
    plt.show()




# # ##################  todo  Moirai  ################
#
# from tqdm import tqdm
# from uni2ts.eval_util.plot import plot_single, plot_next_multi
# from uni2ts.model.moirai.forecast import MoiraiForecast, MoiraiModule
# from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
# from einops import rearrange
#
# seed_everything()
#
# MAX_LEN = 300
# model = MoiraiForecast(
#     module=MoiraiModule.from_pretrained(f"C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai2"),
#     prediction_length=HORIZON,
#     context_length=MAX_LEN,
#     patch_size=32,
#     num_samples=100,
#     target_dim=1,
#     feat_dynamic_real_dim=0,
#     past_feat_dynamic_real_dim=0, )
#
# test_preds = test_targets.copy()
# test_preds.loc[:, 'value'] = 0
# for current_id in tqdm(test_targets['id'].unique()):
#     current_df = df[df["id"] == current_id]
#     context = current_df.iloc[:-1 * HORIZON]
#     context = context["value"].to_numpy().astype(float)[:MAX_LEN]
#     context_ = np.zeros(MAX_LEN)
#
#     context_[-len(context):] = context
#     past_target = rearrange(torch.as_tensor(context_, dtype=torch.float32), "t -> 1 t 1")
#     past_observed_target = torch.ones_like(past_target, dtype=torch.bool)
#     past_observed_target[:-len(context)] = 0
#     past_is_pad = torch.zeros_like(past_target, dtype=torch.bool).squeeze(-1)
#     past_is_pad[:-len(context)] = 1
#
#     forecast = model(
#         past_target=past_target,
#         past_observed_target=past_observed_target,
#         past_is_pad=past_is_pad,
#     )
#     pred = np.median(forecast[0], axis=0).flatten()
#
#     test_preds.loc[test_preds["id"] == current_id, 'value'] = pred.flatten().astype(float)
#
# random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)
#
# print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
# print(
#     f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")
#
# for _id in random_ids:
#     all_series = df[df.id == _id]
#     all_series = all_series.iloc[:-HORIZON - HISTORY, :]
#     all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
#     feats = test_df[test_df.id == _id]
#     targets = test_targets[test_targets.id == _id]
#     preds = test_preds[test_preds.id == _id]
#
#     mae = mean_absolute_error(targets['value'], preds['value'])
#     print(_id, mae)
#     plt.plot(all_series['value'].tolist(), c='k', label='train')
#     plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
#              label='true')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
#     plt.title(f'id {_id}, mae: {mae}')
#     plt.legend()
#     plt.show()

# ############### todo moirai-1.1-R-base ###############
# from tqdm import tqdm
# from uni2ts.eval_util.plot import plot_single, plot_next_multi
# from uni2ts.model.moirai.forecast import MoiraiForecast, MoiraiModule
# from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
# from einops import rearrange
#
# seed_everything()
#
# MAX_LEN = 300
# model = MoiraiForecast(
#     module=MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-base"),
#     prediction_length=HORIZON,
#     context_length=MAX_LEN,
#     patch_size=32,
#     num_samples=100,
#     target_dim=1,
#     feat_dynamic_real_dim=0,
#     past_feat_dynamic_real_dim=0, )
#
# test_preds = test_targets.copy()
# test_preds.loc[:, 'value'] = 0
# for current_id in tqdm(test_targets['id'].unique()):
#     current_df = df[df["id"] == current_id]
#     context = current_df.iloc[:-1 * HORIZON]
#     context = context["value"].to_numpy().astype(float)[:MAX_LEN]
#     context_ = np.zeros(MAX_LEN)
#
#     context_[-len(context):] = context
#     past_target = rearrange(torch.as_tensor(context_, dtype=torch.float32), "t -> 1 t 1")
#     past_observed_target = torch.ones_like(past_target, dtype=torch.bool)
#     past_observed_target[:-len(context)] = 0
#     past_is_pad = torch.zeros_like(past_target, dtype=torch.bool).squeeze(-1)
#     past_is_pad[:-len(context)] = 1
#
#     forecast = model(
#         past_target=past_target,
#         past_observed_target=past_observed_target,
#         past_is_pad=past_is_pad,
#     )
#     pred = np.median(forecast[0], axis=0).flatten()
#
#     test_preds.loc[test_preds["id"] == current_id, 'value'] = pred.flatten().astype(float)
#
# random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)
#
# print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
# print(
#     f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")
#
# for _id in random_ids:
#     all_series = df[df.id == _id]
#     all_series = all_series.iloc[:-HORIZON - HISTORY, :]
#     all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
#     feats = test_df[test_df.id == _id]
#     targets = test_targets[test_targets.id == _id]
#     preds = test_preds[test_preds.id == _id]
#
#     mae = mean_absolute_error(targets['value'], preds['value'])
#     print(_id, mae)
#     plt.plot(all_series['value'].tolist(), c='k', label='train')
#     plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
#              label='true')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
#     plt.title(f'id {_id}, mae: {mae}')
#     plt.legend()
#     plt.show()



# ##################  Chronos  ################
# from chronos import BaseChronosPipeline
# from tqdm import tqdm
#
# seed_everything()
# pipeline = BaseChronosPipeline.from_pretrained(
#     "amazon/chronos-t5-small",  # use "amazon/chronos-bolt-small" for the corresponding Chronos-Bolt model
#     device_map="cuda",  # use "cpu" for CPU inference
#     # torch_dtype=torch.bfloat16,
# )
#
# test_preds = test_targets.copy()
# test_preds.loc[:, 'value'] = 0
# for current_id in tqdm(test_targets['id'].unique()):
#     current_df = df[df["id"] == current_id]
#     context = current_df.iloc[:-1 * HORIZON]
#     pred = pipeline.predict(
#         context=torch.tensor(context["value"].values.flatten().astype(float)),
#         prediction_length=HORIZON,
#         num_samples=1).numpy().flatten()
#     test_preds.loc[test_preds["id"] == current_id, 'value'] = pred
#
# random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)
#
# print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
# print(
#     f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")
#
# for _id in random_ids:
#     all_series = df[df.id == _id]
#     all_series = all_series.iloc[:-HORIZON - HISTORY, :]
#     all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
#     feats = test_df[test_df.id == _id]
#     targets = test_targets[test_targets.id == _id]
#     preds = test_preds[test_preds.id == _id]
#
#     mae = mean_absolute_error(targets['value'], preds['value'])
#     print(_id, mae)
#     plt.plot(all_series['value'].tolist(), c='k', label='train')
#     plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
#              label='true')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
#     plt.title(f'id {_id}, mae: {mae}')
#     plt.legend()
#     plt.show()
#
# from tqdm import tqdm
#
# seed_everything()
# pipeline = BaseChronosPipeline.from_pretrained(
#     "amazon/chronos-t5-base",  # use "amazon/chronos-bolt-small" for the corresponding Chronos-Bolt model
#     device_map="cuda",  # use "cpu" for CPU inference
#     # torch_dtype=torch.bfloat16,
# )
#
# test_preds = test_targets.copy()
# test_preds.loc[:, 'value'] = 0
# for current_id in tqdm(test_targets['id'].unique()):
#     current_df = df[df["id"] == current_id]
#     context = current_df.iloc[:-1 * HORIZON]
#     pred = pipeline.predict(
#         context=torch.tensor(context["value"].values.flatten().astype(float)),
#         prediction_length=HORIZON,
#         num_samples=1).numpy().flatten()
#     test_preds.loc[test_preds["id"] == current_id, 'value'] = pred
#
# random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)
#
# print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
# print(
#     f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")
#
# for _id in random_ids:
#     all_series = df[df.id == _id]
#     all_series = all_series.iloc[:-HORIZON - HISTORY, :]
#     all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
#     feats = test_df[test_df.id == _id]
#     targets = test_targets[test_targets.id == _id]
#     preds = test_preds[test_preds.id == _id]
#
#     mae = mean_absolute_error(targets['value'], preds['value'])
#     print(_id, mae)
#     plt.plot(all_series['value'].tolist(), c='k', label='train')
#     plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
#              label='true')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
#     plt.title(f'id {_id}, mae: {mae}')
#     plt.legend()
#     plt.show()


# ############  timedfm  ############
# from tqdm.notebook import tqdm
# import timesfm
#
# seed_everything()
# tfm = timesfm.TimesFm(
#     hparams=timesfm.TimesFmHparams(
#         backend="gpu",
#         per_core_batch_size=32,
#         horizon_len=HORIZON,
#         num_layers=50,
#         use_positional_embedding=False,
#         context_len=2048,
#     ),
#     checkpoint=timesfm.TimesFmCheckpoint(
#         huggingface_repo_id="google/timesfm-2.0-500m-pytorch"),
# )
#
# test_preds = test_targets.copy()
# test_preds.loc[:, 'value'] = 0
# for current_id in tqdm(test_targets['id'].unique()):
#     current_df = df[df["id"] == current_id]
#     context = current_df.iloc[:-1 * HORIZON]
#     pred, experimental_quantile_forecast = tfm.forecast(
#         [context["value"].values.flatten().astype(float)],
#         freq=[1], )
#
#     test_preds.loc[test_preds["id"] == current_id, 'value'] = pred.flatten().astype(float)
#
# random_ids = np.random.choice(test_targets['id'].unique(), 10, replace=False)
#
# print(f"all mae: {mean_absolute_error(test_targets['value'], test_preds['value'])}")
# print(
#     f"random 10 mae: {mean_absolute_error(test_targets.loc[test_targets['id'].isin(random_ids), 'value'], test_preds.loc[test_preds['id'].isin(random_ids), 'value'])}")
#
# for _id in random_ids:
#     all_series = df[df.id == _id]
#     all_series = all_series.iloc[:-HORIZON - HISTORY, :]
#     all_series = all_series.iloc[-np.minimum(len(all_series), 100):]
#     feats = test_df[test_df.id == _id]
#     targets = test_targets[test_targets.id == _id]
#     preds = test_preds[test_preds.id == _id]
#
#     mae = mean_absolute_error(targets['value'], preds['value'])
#     print(_id, mae)
#     plt.plot(all_series['value'].tolist(), c='k', label='train')
#     plt.plot([np.NaN] * len(all_series['value']) + feats['value'].tolist(), c='b', label='context')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + targets['value'].tolist(), c='g',
#              label='true')
#     plt.plot([np.NaN] * (len(feats['value']) + len(all_series['value'])) + preds['value'].tolist(), c='r', label='pred')
#     plt.title(f'id {_id}, mae: {mae}')
#     plt.legend()
#     plt.show()