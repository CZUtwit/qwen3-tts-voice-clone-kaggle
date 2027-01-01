# Qwen3-TTS 声音克隆口播（Kaggle 免费显卡）

用阿里开源的 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 克隆自己的声音，在 Kaggle 免费 T4 显卡上合成口播音频。

## 配置（实测选定）

- 模型：`Qwen/Qwen3-TTS-12Hz-1.7B-Base`（克隆专用型号）
- 参考录音：整段约 15–30 秒本人录音，ICL 模式（连语气节奏一起学）
- Kaggle T4 是 Turing 架构：必须 `fp16 + SDPA`，不支持 bf16 / FlashAttention-2
- 每批 6 行，行间静音 0.28 秒，输出 wav + mp3

## 用法

1. 在 Kaggle 新建 Notebook，开启 GPU 和联网
2. 录一段 15–30 秒参考音（安静环境，手机离嘴 15–20cm，自然语气），念的内容要和脚本里的 `REF_TEXT` 逐字对应
3. 把参考录音 mp3 转成 base64，填进脚本的 `__REF_B64__` 占位符
4. 把稿子逐行填进 `LINES`（英文和数字改成读音友好写法，如 +1 写「加一」）
5. Save & Run All，排队期间不要重复推送，跑完在 Output 下载 mp3

## 注意

- 参考录音是你的声纹样本，只放在自己的私有环境里，不要公开、不要外发
- 本仓库不含任何人的声音文件
- 发布 AI 配音视频时按平台要求标注 AI 生成
