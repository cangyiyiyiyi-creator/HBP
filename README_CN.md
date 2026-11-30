# HBP代码

本目录整理了HBP（历史观测边界传播）的模型、训练、推理和必要依赖，供单独上传GitHub。模型的六个源码文件与既有核验版本逐字节一致，哈希见`SOURCE_IDENTITY.json`。

## 目录

| 文件 | 内容 |
|---|---|
| `hbp_source/model.py` | HBP历史残差中心化、质量/支撑传播、冲突衰减与接收 |
| `hbp_source/`其他文件 | HBP调用的编码器、空间反馈、观测锚点、CUDA检查和几何缓存 |
| `train_prepared.py` | 训练、完整开发评价、选点与断点恢复 |
| `cli.py` | 合成演示和权重推理 |
| `inputs.py` | 十四组99通道输入检查和批构建 |
| `make_training_fixture.py` | 用于检查程序的合成数据生成器 |
| `INPUT_OUTPUT.md` | 输入、监督标签和输出格式 |
| `TRAINING_RECIPE.md` | 正式下游训练配置 |
| `configs/initializations.json` | 显示编号与真实训练seed对应 |

`rfa_reference.py`、`links_reference.py`、`obct_guarded.py`和`original.py`是HBP继承并使用的必要组件。保留这些文件才能完整运行HBP。

## 环境与运行

Linux，Python 3.9及以上；NumPy 1.26.4、SciPy 1.13.1、PyTorch 2.8.0。完整模型需要NVIDIA CUDA，几何缓存保留至少12 GiB可用主机内存检查。先安装适合显卡的官方PyTorch版本，再安装依赖：

```sh
python -m pip install -r requirements.txt
python -B cli.py demo --device cpu
python -B cli.py demo --device cuda
```

CPU命令检查真实历史传播子算子；CUDA命令以合成输入和随机权重运行完整模型。真实推理命令：

```sh
python -B cli.py infer --input prepared_case.npz --weights selected_hbp.pt --output prediction.npz
```

输入需按`INPUT_OUTPUT.md`准备好十四组数组，包含固定teacher生成的特征；原生卫星文件需要先完成上游准备。权重是兼容HBP的state_dict。输出为对流层NO₂柱量的log10值，线性单位是10¹⁵ molecules/cm²；K上的当前观测精确保留。

训练命令：

```sh
python -B train_prepared.py --manifest cases.json --output outputs/hbp_s3 --seed 3
```

默认7200步、每200步完整开发评价，batch=4、Adam学习率0.001，按开发总体对数MAE最低且最早节点选点。同一选中权重用于后续评价。该独立训练入口串行读取准备数据。

## 初始化编号

| 显示编号 | 实际训练RNG seed |
|---|---|
| 0 | 0 |
| 1 | 3 |
| 2 | 4 |
| 3 | 2 |
| 4 | 6 |

`--seed`传入右列真实RNG种子。显示编号只是结果展示编号，不能据此改写历史权重或训练种子。

## Pretrained weights and license

The repository now includes the frozen step-7000 teacher and ten HBP checkpoints,
covering five initializations and two validation criteria. See `pretrained/README.md`
and `WEIGHTS_MANIFEST.json` for download paths, checkpoint identities and SHA256.

```sh
python -B verify_weights.py
python -B verify_weights.py --load
```

Code and the supplied weights use the MIT License. Real observations and prepared
cases are not included. 已补齐正式teacher7000的结构与特征生成程序：`teacher_source/teacher.py`、`teacher_source/network.py`、`teacher_source/legacy_ops.py`及根目录`teacher_generate.py`。该教师在7200步预算内选中7000步，所有HBP初始化共享同一教师。

```sh
python -B verify_weights.py --load
python -B teacher_generate.py --input prepared49.npz --output prepared99.npz
python -B cli.py infer --input prepared99.npz --weights pretrained/hbp/original/hbp_init1_rng3_step4400.pt --output prediction.npz
```

`prepared49.npz`包含五组准备输入及经纬度；其中四组进入教师网络，`extra_climate`与坐标参与派生特征构建。完整合同见`TEACHER_INPUT.md`。输出为HBP所需的十四组99通道输入。本地合成输入上与封存生成器逐位一致，10个HBP权重均通过CUDA前向和K上精确保留核验；记录见`TEACHER_VERIFICATION.json`。


## Fixed experiment inputs and reproducibility

The exact train/dev/test registry (1,920/647/974 cases), packed K/Q masks, input verification, batch teacher generation, CUDA prediction and original-linear-reference scoring are documented in [repro/README.md](repro/README.md). 完整实验输入及标签可从 [HBP 数据 Release](https://github.com/cangyiyiyiyi-creator/HBP/releases/tag/hbp-data-20261130) 下载。数据来源与合并校验方法见 [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)。 The original `xs[0]` contains spatially interpolated values outside K; these values must be preserved.
