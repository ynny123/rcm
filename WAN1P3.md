# Wan2.1 T2V 1.3B 纯 sCM 蒸馏与 VBench

在 NVlabs/rcm 仓库根目录运行 `run_wan1p3.py`。已对照版本为 `ed3cb14`。脚本为单节点 Linux + NVIDIA CUDA 环境编写，依赖仓库中的 Wan、VAE、Triton JVP 和评估代码。Windows 桌面可以存放文件，训练请在 Linux GPU 环境运行。

## 快速开始

把三个训练文件放进脚本同级的 `rcm_ckpt/`。脚本按文件名自动查找教师 `Wan2.1-T2V-1.3B.pth`、VAE `Wan2.1_VAE.pth` 和负提示词 `umT5_wan_negative_emb.pt`。也支持短文件名 `teacher.pth`、`vae.pth` 和 `neg.pt`。两套文件名同时存在时优先选择长文件名。

```bash
python run_wan1p3.py ./datasets --gpus 1 --stage train --check
python run_wan1p3.py ./datasets --gpus 1 --stage train --time-weight cos --out outputs/wan_scm_cos
```

第一条命令显示权重路径并检查输入。第二条启动训练，默认全局 batch 为 256，训练 20,000 步。仅有三个训练文件时请保留 `--stage train`，省略时还会检查评估资源。

用 `--gpus 1` 指定单卡，单节点 8 卡改为 `--gpus 8`。脚本在内部启动 torchrun，按 `CUDA_VISIBLE_DEVICES` 的顺序选取设备。全局 batch 必须能被卡数整除。旧写法 `./datasets 1` 仍可使用，卡数只需指定一次。

完整写法的路径依次为教师权重、训练数据和评估资源目录。省略评估资源目录时从教师所在目录查找配套文件。

```bash
python run_wan1p3.py /data/wan/Wan2.1-T2V-1.3B.pth /data/wan480p /data/wan --gpus 8
```

默认完成训练后对最终 EMA 做一次完整 VBench。可先验证输入或将训练、评估拆到不同环境中运行。

```bash
python run_wan1p3.py /data/wan /data/wan480p /data/wan --gpus 8 --stage train --check
python run_wan1p3.py /data/wan /data/wan480p /data/wan --gpus 8 --stage train --save-every 10
python run_wan1p3.py /data/wan /data/wan480p /data/wan --gpus 8 --stage train --save-every 10 --resume
python run_wan1p3.py /data/wan /data/wan480p /data/wan --gpus 8 --stage eval
```

`--check` 不占用训练卡，检查当前阶段所需文件和首批数据，不会遍历全部分片或尝试运行所有评分模型。正式运行前可做小规模验证，使用独立的输出目录。

```bash
python run_wan1p3.py /data/wan /data/wan480p /data/wan --gpus 1 --stage train \
  --global-batch 1 --steps 2 --warmup 1 --out outputs/wan_smoke
```

## 文件约定

```text
/data/wan/
  Wan2.1-T2V-1.3B.pth
  Wan2.1_VAE.pth
  umT5_wan_negative_emb.pt
  models_t5_umt5-xxl-enc-bf16.pth
  prompts.json                       可选，默认读取仓库自带提示词
  vbench/                            可选，VBench 本地评估模型缓存
/data/wan480p/
  shard-00000.tar
  shard-00001.tar
  ...
```

- [模型文件](https://huggingface.co/worstcoder/Wan/tree/main)中只需下载上述权重。前三个文件足以训练。兼容测速目录的 teacher.pth、vae.pth、neg.pt。教师使用 rCM 的 PyTorch 单文件权重，直接加载，无需 DCP。脚本也接受教师所在目录。
- [480p 合成数据](https://huggingface.co/datasets/worstcoder/Wan_datasets/tree/main/Wan2.1_14B_480p_16%3A9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K)采用未压缩的 WebDataset tar。脚本按相同键配对 latent.pt 和 embed.pt，依赖预计算文本向量。支持分片目录、含官方 480p 子目录的父目录、单个完整 tar。不要使用只有分片头部的 sample.tar。数据顺序按 epoch 对分片和分片内样本分别洗牌，按全局样本编号分配给各卡。每条取前 20 个 latent 帧，经过 VAE 解码、截值和重编码。
- 评估资源路径也可给 umT5 的 .pth 文件或评估提示词 .json 文件。默认在其所在目录、教师所在目录依次找 VAE 和负提示词。可用 `--vae`、`--negative`、`--t5`、`--prompts`、`--vbench-cache` 指定路径。
- 评估阶段还要能加载 google/umt5-xxl 的 tokenizer。离线使用请预先填充 Hugging Face 缓存。VBench 的模型缓存按 VBench 的目录结构组织。指定本地缓存时启用本地模型模式，个别维度仍可能下载文件。仅使用可信来源的模型文件。

## 环境

新环境参照[仓库说明](README.md)安装 PyTorch、与 CUDA 匹配的 FlashAttention 2 及其余依赖。测试机器为 A100 80GB、Python 3.10、torch 2.7.1+cu128、FlashAttention 2.8.3。该入口直接使用仓库网络和 PyTorch fused AdamW，纯训练不要求 Transformer Engine、Megatron、W&B 或 umT5。每张卡保留完整的模型和优化器副本，请预留显存余量。另需 matplotlib、einops 和 torchvision。

评估依赖见[仓库 VBench 说明](evaluation/vbench_text2video/README.md)。可使用独立评估环境，安装以下依赖并保证 CUDA 与 PyTorch 版本兼容。

```bash
python -m pip install 'transformers==4.51.3' sentencepiece ftfy 'imageio[ffmpeg]' vbench==0.1.5
python -m pip install 'detectron2@git+https://github.com/facebookresearch/detectron2.git'
```

## 默认配方和开销

依据 [rCM 论文表 4 与附录 D、E](https://arxiv.org/pdf/2510.08431#page=20)。论文表 4 给出 10k 的联合训练，图 9 的单独 sCM 示例为 20k。这里默认 `--steps 20000`，全程只更新学生，不构建 fake score，不做 DMD。其余沿用相应的 Wan 1.3B 设置。

| 项目 | 设置 |
|---|---|
| 学生 | 从冻结的 1.3B 教师初始化 |
| 全局 batch | 256，每卡一次 1 条，自动累积 256 / 卡数次 |
| 优化器 | AdamW，学习率 2e-6，betas (0, 0.999)，权重衰减 0.01，无梯度裁剪 |
| 精度与并行 | BF16 前后向，FP32 主参数、梯度累积和优化器，单节点 NCCL 数据并行，CP=1 |
| sCM | TrigFlow，教师 CFG=5，逐样本 L2 + 0.1，求和后乘 100，无 logvar |
| 切向预热 | 1,000 步，与本地 rCM 一致，JVP 项从第一步起参与 |
| 时间 | log z 服从 N(−0.8, 1.6²)，t = atan(√20 z)，等效 log σ 均值约 0.697866 |
| EMA | power EMA，长度 0.05，以 FP32 主参数更新 |

与原仓库的联合训练入口相比，这里使用逐卡复制的网络和 FP32 累积，在优化器更新前统一平均梯度。遇到非有限损失或梯度将报错停止，方便排查。每次训练都需要完整数据与教师。小规模测试会循环数据，无法衡量生成质量。

8 卡需要每卡累积 32 次才完成一次更新。单卡短测每个微批约 27 秒，不能当作 8 卡实测的更新速度。默认 500 步的存档间隔对短时任务较长，可按任务时限调小。改变 `--global-batch` 会改变训练配方。

## 固定时间采样，调整有效权重

默认 `--time-weight original` 保留原版。下列命令用单卡、全局 batch 1 测试角时间权重。将 cos 换成 fm 并另设输出目录即可测 FM 权重。正式训练如需默认全局 batch 256 和 20k 步，去掉 --global-batch 1 和 --steps 5。

```bash
python run_wan1p3.py ./datasets --gpus 1 --stage train \
  --global-batch 1 --steps 5 --time-weight cos --out outputs/wan_cos_test
```

继续使用原采样器，令 $\mu=-0.8+\tfrac12\log 20$，$\log\tan t\sim\mathcal N(\mu,1.6^2)$。用 $\phi_{\mu,1.6}$ 表示该正态密度，角时间密度为

$$
q_t(t)=\frac{\phi_{\mu,1.6}(\log\tan t)}{\sin t\cos t}.
$$

从第一步起，逐视频将原始 sCM 标量损失乘以 $w(t)$ 再反传。保留原来的 100 倍损失系数、1,000 步切向预热和 L2 归一化。没有自适应采样、残差裁剪、权重截断或批内权重归一化。分布尾部的逆密度可能很大。

| --time-weight | 外乘系数 $w(t)$ | 预热后小残差下的有效权重，略去共有常数 |
|---|---|---|
| original | $1$ | 角时间 $q_t(t)\cos t$ |
| cos | $1/q_t(t)$ | 角时间 $\cos t$ |
| fm | $2/q_t(t)$ | 原生 FM 时间 $2(1-u)$ |

预热结束后，沿教师轨迹记 $R_t=df_\theta/dt$，则归一化前的切向量为 $g=\cos t\,R_t$。更新里乘在 $R_t$ 上的系数正比于

$$
\frac{q_t(t)w(t)\cos t}{1+\lVert g\rVert_2/0.1}.
$$

表中形状只在 $\lVert g\rVert_2\ll0.1$ 时成立。预热期间切向量公式也不同。

FM 时间 $u=\sin t/A$，其中 $A=\cos t+\sin t$，$u=1$ 是噪声端。Wan 的原生速度输出为 $v_\theta$，角时间速度为 $F_\theta$，两者给出同一个 $f_\theta=\cos t\,x_t-\sin t\,F_\theta=x_u-u v_\theta$。同时变换网络参数的雅可比 $J_F=J_v/A$、轨迹残差 $R_t=R_u/A^2$ 和积分元 $dt=A^2du$，得到

$$
\cos t\,J_F^\top R_t\,dt=(1-u)\,J_v^\top R_u\,du.
$$

因此两个选项共用 TrigFlow 训练代码，fm 的外乘系数恰为 cos 的两倍。只对时间密度换元无法得到这个关系。续跑时需保持同一选项，旧检查点按 original 处理。

## 输出和续跑

`--out` 默认指向当前工作目录下的 `outputs/wan1p3_scm`。

按首页命令启动的任务，在相同环境下执行以下两条命令可先检查断点，再恢复训练。

```bash
python run_wan1p3.py ./datasets --gpus 1 --stage train --time-weight cos --out outputs/wan_scm_cos --resume --check
python run_wan1p3.py ./datasets --gpus 1 --stage train --time-weight cos --out outputs/wan_scm_cos --resume
```

检查时读取 `latest.pt` 的训练配置和数据位置，显示已训练步数和剩余步数。真正启动训练时再加载学生权重、优化器和 EMA。若中断发生在第一次存档前，请换用新目录重新开始。

- `train.jsonl` 每次更新记录加权后的 `loss`、原始 `unweighted_loss`、平均倍率 `mean_weight`、模式 `time_weight`、归一化前切向 L2、角时间均值、预热比例、梯度范数和显存。切向 L2 远大于 0.1 时，未加权损失接近 100。
- `latest.pt` 每隔 `--save-every` 步及最后一步原子替换，包含 FP32 主参数、AdamW 状态、EMA、步数、数据游标和配方。单份约 22.7 GB，请预留至少约 55 GB 以便临时文件与旧检查点共存，另计视频和评分模型。续跑要求训练配置、卡数和数据一致，`--steps` 指总步数。若从上次存档重算，追加日志里可能有重复步号。
- `ema.pth` 训练结束导出独立的 EMA 权重，可直接交给官方双向 Wan 采样器。评估其他已导出的 EMA 时用 `--stage eval --ema /path/to/ema.pth`。完整训练检查点 latest.pt 只用于恢复。
- `--stage sample` 只生成评估视频。默认使用仓库 944 条增强提示词，每条 5 个种子，4 步采样，81 帧，832 × 480，16 fps，学生无额外 CFG。初始 σ=1600，角时间中间点 1.3、1.0、0.6 转成了采样器的 RF 时间。视频保存在 `vbench_<标识>/videos/`。相同输入可重复运行，官方采样器跳过已存在的视频，中途中断后应清理损坏的单个视频再续跑。
- `--stage score` 对上一次完整采样结果运行全部 16 个维度，已完成维度可复用。结果位于对应目录的 `scores/` 和 `scores.txt`，含 Quality、Semantic、Total。文件 `vbench_latest.txt` 指向上次通过完整性检查的采样目录。训练和评估分开运行时使用相同的 `--out`。
