# Wan 480p 训练数据

从 [Wan 480p 合成数据集](https://huggingface.co/datasets/worstcoder/Wan_datasets/tree/main/Wan2.1_14B_480p_16%3A9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K) 下载完整的 `shard-00000.tar` 等分片，放在本目录，无需解压。短测可以只用一个完整分片。

每条样本需要同名配对的 `.latent.pt` 和 `.embed.pt`。脚本读取视频潜变量和预计算的文本向量。续训时请保持分片集合和内容不变。

放好[训练权重](../rcm_ckpt/)后，在仓库根目录检查输入。

```bash
python run_wan1p3.py ./datasets --gpus 1 --stage train --check
```

Git 忽略本目录里除本说明以外的文件。
