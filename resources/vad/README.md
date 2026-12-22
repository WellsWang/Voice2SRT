# 内置 Silero VAD 模型

`silero_vad.onnx` 是 Voice2SRT 随应用分发的帧级语音活动检测模型，运行时由
`onnxruntime` 在 CPU 上以 16 kHz 单声道、512 采样（32 ms）帧推理，不联网、
不依赖 torch。

## 来源与版本

- 项目：[snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- 文件路径：`src/silero_vad/data/silero_vad.onnx`
- 取得时提交：`57053ec6ef95ab4704d380e3ff5b98c2f093586c`（提交信息 `v6.3 models`，2026-11-20）
- 下载地址：<https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx>
- 文件大小：2,204,103 字节
- SHA-256：`F6F4407B41E05E277E7F5CFD9B9AE957B1DFE763C6076A934734C0B448E09B31`
- 许可证：MIT（见同目录 `LICENSE`，Copyright (c) 2020-present Silero Team）

## 使用约定

- 模型输入：`input`（形状 `[batch, 576]`：前 64 个采样为上一帧尾部上下文，
  随后是当前 512 采样帧）、`state`（`[2, batch, 128]`，每段音频开始时清零）、
  `sr`（标量 `16000`）。
- 模型输出：`output`（`[batch, 1]` 当前帧语音概率）、`stateN`（下一帧状态）。
- 只有当文件缺失或损坏时才需要重新获取：从上面的地址下载并核对 SHA-256 后放回
  本目录即可；应用不会在启动时联网下载该文件。

## 升级步骤

1. 替换 `silero_vad.onnx`；
2. 核对输入/输出签名与 `voice2srt/audio/vad.py` 的约定一致（512 帧、64 上下文）；
3. 更新本文件的提交、大小与 SHA-256；
4. 运行 `pytest tests/audio -q` 验证真实模型冒烟测试。
