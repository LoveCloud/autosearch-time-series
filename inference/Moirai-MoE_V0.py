# todo 虚拟环境：C:\Users\ai2\.conda\envs\hltime2

import torch
import matplotlib.pyplot as plt
import pandas as pd
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.split import split
from huggingface_hub import hf_hub_download

from uni2ts.eval_util.plot import plot_single
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
import warnings
warnings.filterwarnings('ignore')

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

if __name__ == '__main__':

    MODEL = "moirai2"  # model name: choose from {'moirai', 'moirai-moe', 'moirai2'}
    SIZE = "small"  # model size: choose from {'small', 'base', 'large'}
    PDT = 20  # prediction length: any positive integer
    CTX = 200  # context length: any positive integer
    PSZ = "auto"  # patch size: choose from {"auto", 8, 16, 32, 64, 128}
    BSZ = 32  # batch size: any positive integer
    TEST = 100  # test set length: any positive integer

    # Read data into pandas DataFrame
    # url = (
    #     "https://gist.githubusercontent.com/rsnirwan/c8c8654a98350fadd229b00167174ec4"
    #     "/raw/a42101c7786d4bc7695228a0f2c8cea41340e18f/ts_wide.csv"
    # )
    # df = pd.read_csv(url, index_col=0, parse_dates=True)
    df = pd.read_csv("data/ts_wide.csv", index_col=0, parse_dates=True)

    # Convert into GluonTS dataset
    ds = PandasDataset(dict(df))

    # Split into train/test set
    train, test_template = split(
        ds, offset=-TEST
    )  # assign last TEST time steps as test set

    # Construct rolling window evaluation
    test_data = test_template.generate_instances(
        prediction_length=PDT,  # number of time steps for each prediction
        windows=TEST // PDT,  # number of windows in rolling window evaluation
        distance=PDT,  # number of time steps between each window - distance=PDT for non-overlapping windows
    )

    # Prepare pre-trained model by downloading model weights from huggingface hub
    if MODEL == "moirai":
        model = MoiraiForecast(
            # module=MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-{SIZE}"),
            module=MoiraiModule.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai"),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=PSZ,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=ds.num_feat_dynamic_real,
            past_feat_dynamic_real_dim=ds.num_past_feat_dynamic_real,
        )
    elif MODEL == "moirai-moe":
        model = MoiraiMoEForecast(
            # module=MoiraiMoEModule.from_pretrained(f"Salesforce/moirai-moe-1.0-R-{SIZE}"),
            module=MoiraiMoEModule.from_pretrained(
                "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=16,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=ds.num_feat_dynamic_real,
            past_feat_dynamic_real_dim=ds.num_past_feat_dynamic_real,
        )
    elif MODEL == "moirai2":
        model = Moirai2Forecast(
            # module=Moirai2Module.from_pretrained(
            #     f"Salesforce/moirai-2.0-R-small",
            # ),
            module=Moirai2Module.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai2"),
            prediction_length=100,
            context_length=1680,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )

    predictor = model.create_predictor(batch_size=BSZ)
    forecasts = predictor.predict(test_data.input)

    input_it = iter(test_data.input)
    label_it = iter(test_data.label)
    forecast_it = iter(forecasts)

    inp = next(input_it)
    label = next(label_it)
    forecast = next(forecast_it)

    plot_single(
        inp,
        label,
        forecast,
        context_length=200,
        name="pred",
        show_label=True,
    )
    plt.show()


    # # 示例：绘制前5个预测结果
    # for i in range(5):
    #     inp = next(input_it)
    #     label = next(label_it)
    #     forecast = next(forecast_it)
    #
    #     plot_single(
    #         inp,
    #         label,
    #         forecast,
    #         context_length=200,
    #         name=f"pred_{i}",
    #         show_label=True,
    #     )
    #     plt.title(f" Moirai-MoE模型 pred_{i}")  # 使用中文标题
    #     plt.show()


