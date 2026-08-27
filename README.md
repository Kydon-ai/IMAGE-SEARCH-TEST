# image-search

一个使用 TypeScript 和 Transformers.js 实现的本地文字搜图实验项目。

项目会把文字查询和图片分别编码成 CLIP 向量，再通过余弦相似度进行排序，输出最匹配的图片路径。当前使用多语言文字模型配合 CLIP 图像模型，支持中文和英文查询。

## 功能

- 使用中文或英文描述搜索本地图片。
- 支持直接传入多个图片绝对路径进行测试。
- 支持递归扫描文件夹下的图片文件。
- 支持 Windows/Node.js CPU 环境运行的 `q8` 量化模型。
- 模型首次运行时自动从 Hugging Face 下载并缓存。

## 环境要求

- Node.js 20 或更高版本。
- npm。
- 能够访问 Hugging Face；如果需要完全离线运行，请提前准备本地模型文件。

## 安装

```bash
npm install
```

## 常用命令

检查 TypeScript 类型：

```bash
npm run typecheck
```

编译到 `dist`：

```bash
npm run build
```

运行编译后的入口程序：

```bash
npm start
```

直接使用 `tsx` 运行文字搜图测试：

```bash
npx tsx src/text-search-test.ts "大哭"
```

也可以使用 npm script。参数前的 `--` 不能省略：

```bash
npm run search:test -- "大哭"
```

## 文字搜图

### 使用脚本中的默认图片列表

不传图片路径时，脚本会使用 `src/text-search-test.ts` 中的 `DEFAULT_IMAGES`：

```bash
npx tsx src/text-search-test.ts "大哭"
```

如果默认路径不是当前电脑上的路径，请先修改 `DEFAULT_IMAGES`，或者直接传入图片路径。

### 指定图片路径

```powershell
npx tsx src/text-search-test.ts `
  "expressed doubts" `
  "C:/Users/lqd/Pictures/人物头像/chacha/疑问.png" `
  "C:/Users/lqd/Pictures/人物头像/chacha/大哭.png"
```

也可以使用 npm script：

```powershell
npm run search:test -- `
  "expressed doubts" `
  "C:/Users/lqd/Pictures/人物头像/chacha/疑问.png" `
  "C:/Users/lqd/Pictures/人物头像/chacha/大哭.png"
```

输出中的分数用于排序，分数越高表示模型认为图片与查询越相似。这个分数不是概率，不同查询之间不适合直接比较。

### 查询建议

对于表情包等细粒度图片，建议使用更完整的描述，例如：

```text
一个表达疑惑的表情包
一个人正在大哭
an image expressing doubt
a crying reaction sticker
```

CLIP 更擅长匹配整体语义。仅输入一个非常抽象的英文单词时，多个图片的分数可能比较接近，这是模型能力和图片内容共同造成的正常现象。

## 扫描图片目录

`src/utils/image-files.ts` 会递归扫描目录，并输出图片的绝对路径。支持的扩展名包括：

`.avif`、`.bmp`、`.gif`、`.heic`、`.heif`、`.jpeg`、`.jpg`、`.png`、`.tif`、`.tiff`、`.webp`

直接运行：

```powershell
npx tsx src/utils/image-files.ts "C:/Users/lqd/Pictures/人物头像"
```

输出格式为带双引号的字符串，每行一个路径，例如：

```text
"C:\Users\lqd\Pictures\人物头像\chacha\大哭.png",
"C:\Users\lqd\Pictures\人物头像\chacha\疑问.png"
```

## 模型

当前使用以下模型组合：

- 文字模型：[`aurantium/clip-ViT-B-32-multilingual-v1`](https://huggingface.co/aurantium/clip-ViT-B-32-multilingual-v1)
- 图像模型：[`Xenova/clip-vit-base-patch32`](https://huggingface.co/Xenova/clip-vit-base-patch32)
- 量化类型：`q8`

这是一个文字模型和图像模型的配对使用方案。多语言文字模型基于与 CLIP ViT-B/32 图像编码器对齐的多语言文本编码器，因此可以同时处理中文和英文查询。

第一次运行会看到类似下面的加载过程：

```text
Loading multilingual text/image models (q8)...
```

模型下载完成后，Transformers.js 会使用本地缓存。首次下载耗时和缓存位置取决于网络环境及 Transformers.js 配置。

## 本地模型与离线运行

如需把模型放进客户端，或者在没有网络的环境运行，可以将模型文件放到指定目录，并设置 `CLIP_LOCAL_MODEL_DIR`：

```powershell
$env:CLIP_LOCAL_MODEL_DIR = "$PWD\models"
npx tsx src/text-search-test.ts "大哭"
```

目录需要按照模型 ID 保留层级，示例：

```text
models/
├─ aurantium/
│  └─ clip-ViT-B-32-multilingual-v1/
│     ├─ config.json
│     ├─ tokenizer.json
│     ├─ tokenizer_config.json
│     └─ onnx/
│        └─ model_quantized.onnx
└─ Xenova/
   └─ clip-vit-base-patch32/
      ├─ config.json
      ├─ preprocessor_config.json
      └─ onnx/
         └─ vision_model_quantized.onnx
```

如果没有设置 `CLIP_LOCAL_MODEL_DIR`，脚本会默认从 Hugging Face 加载模型。

## 项目结构

```text
image-search/
├─ src/
│  ├─ index.ts                 # 应用入口
│  ├─ text-search-test.ts      # 文字搜图测试脚本
│  └─ utils/
│     └─ image-files.ts        # 递归扫描图片目录
├─ package.json
├─ tsconfig.json
└─ README.md
```

## 常见问题

### Windows 下出现 `InsertedPrecisionFreeCast` 或 ONNX 初始化错误

项目默认使用 `q8`，它对 Windows/Node.js CPU 环境兼容性更好。不要直接把模型改成 `q4f16`；该量化格式在部分 CPU 后端会触发 ONNX Runtime 图优化错误。

### 路径包含空格或中文

请使用引号包住路径，并建议使用 `/` 或 PowerShell 反引号续行：

```powershell
npx tsx src/text-search-test.ts "大哭" "C:/图片目录/我的图片.png"
```

### 英文搜索结果不理想

请确认当前使用的是上面的多语言文字模型，而不是 English-only 的 CLIP 文字模型。对于 `doubts` 这类抽象词，建议改成完整描述，例如 `an image expressing doubt` 或 `一个表达疑惑的表情包`。

### 第一次运行很慢

第一次运行需要下载模型并初始化 ONNX Runtime。下载完成后会复用缓存；实际速度还取决于图片数量，因为当前测试脚本会逐张读取并计算图片向量。

## 许可证

项目代码当前使用 ISC 许可证。模型权重请分别查看对应 Hugging Face 模型仓库的许可证和使用限制。
