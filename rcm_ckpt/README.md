# Wan 1.3B 训练权重

从 [Wan 权重目录](https://huggingface.co/worstcoder/Wan/tree/main) 下载以下三个文件，直接放在本目录。脚本会按表中任一文件名查找，优先选用完整文件名。

| 用途 | 完整文件名 | 兼容的短文件名 |
|---|---|---|
| 教师模型和学生初始化 | `Wan2.1-T2V-1.3B.pth` | `teacher.pth` |
| 视频编解码器 | `Wan2.1_VAE.pth` | `vae.pth` |
| 教师 CFG 负提示词向量 | `umT5_wan_negative_emb.pt` | `neg.pt` |

纯训练使用 `--stage train`。VBench 评估还需要完整的 umT5 编码器等资源，见[评估说明](../WAN1P3.md#文件约定)。

训练生成的 `latest.pt` 和 `ema.pth` 保留在 `--out` 目录。Git 忽略本目录里除本说明以外的文件。
