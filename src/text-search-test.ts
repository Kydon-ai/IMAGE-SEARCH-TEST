import {
  AutoProcessor,
  AutoTokenizer,
  AutoModel,
  CLIPVisionModelWithProjection,
  RawImage,
  env,
} from "@huggingface/transformers";

import { listImageFiles } from "./utils/image-files";
import path from "node:path";

const TEXT_MODEL_ID = "aurantium/clip-ViT-B-32-multilingual-v1";
const IMAGE_MODEL_ID = "Xenova/clip-vit-base-patch32";
// q8 is more compatible with Windows/Node CPU than q4f16.
const MODEL_DTYPE = "q8" as const;


type SearchResult = {
  image: string;
  score: number;
};

/** 可按图库内容继续补充的常见中文词视觉同义提示。 */
const QUERY_ALIASES: Record<string, string[]> = {
  大便: ["便便", "一坨大便", "a pile of poop"],
  便便: ["大便", "一坨便便", "a pile of poop"],
  屎: ["大便", "一坨屎", "a pile of poop"],
};

/** 根据用户查询生成对应语言的多个语境提示，提升短词搜索的稳定性。 */
function buildQueryPrompts(query: string): string[] {
  const hasChinese = /[\u4e00-\u9fff]/u.test(query);

  if (!hasChinese) {
    return [
      query,
      `a sticker expressing ${query}`,
      `an image showing ${query}`,
    ];
  }

  const prompts = [
    query,
    `${query}相关的表情包`,
    `一张关于${query}的卡通图片`,
  ];

  return [...prompts, ...(QUERY_ALIASES[query.trim()] ?? [])];
}

/** 使用多语言文本模型生成已经投影到 CLIP 空间的文字向量。 */
async function encodeText(
  model: Awaited<ReturnType<typeof AutoModel.from_pretrained>>,
  tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>,
  prompts: string[],
): Promise<Float32Array> {
  const inputs = tokenizer(prompts, { padding: true, truncation: true });
  const output = await model(inputs);
  return output.sentence_embedding.data as Float32Array;
}

/** 对单个向量执行 L2 归一化，便于使用点积计算余弦相似度。 */
function normalizeEmbedding(embedding: Float32Array): Float32Array {
  let squaredNorm = 0;
  for (const value of embedding) {
    squaredNorm += value ** 2;
  }

  const norm = Math.sqrt(squaredNorm) || 1;
  return embedding.map((value) => value / norm);
}

/**
 * 对批量向量逐行执行 L2 归一化。
 *
 * 文本编码器返回的是 [promptCount, embeddingDimension]，不能把整个
 * 批次拼成一个长向量后再归一化，否则每条提示词的余弦相似度会被扭曲。
 */
function normalizeBatchEmbeddings(
  embeddings: Float32Array,
  rowCount: number,
): Float32Array {
  if (rowCount <= 0 || embeddings.length % rowCount !== 0) {
    throw new Error(
      `Invalid embedding shape: ${embeddings.length} values for ${rowCount} rows`,
    );
  }

  const dimension = embeddings.length / rowCount;
  const normalized = new Float32Array(embeddings.length);

  for (let row = 0; row < rowCount; row += 1) {
    const offset = row * dimension;
    let squaredNorm = 0;

    for (let dimensionIndex = 0; dimensionIndex < dimension; dimensionIndex += 1) {
      const value = embeddings[offset + dimensionIndex];
      squaredNorm += value ** 2;
    }

    const norm = Math.sqrt(squaredNorm) || 1;
    for (let dimensionIndex = 0; dimensionIndex < dimension; dimensionIndex += 1) {
      normalized[offset + dimensionIndex] =
        embeddings[offset + dimensionIndex] / norm;
    }
  }

  return normalized;
}

/** 计算图片与多条文本提示中的最佳余弦相似度。 */
function bestPromptSimilarity(
  textEmbeddings: Float32Array,
  imageEmbedding: Float32Array,
  promptCount: number,
): number {
  const embeddingDimension = imageEmbedding.length;
  let bestScore = Number.NEGATIVE_INFINITY;

  for (let prompt = 0; prompt < promptCount; prompt += 1) {
    const offset = prompt * embeddingDimension;
    let score = 0;

    for (let dimension = 0; dimension < embeddingDimension; dimension += 1) {
      score += textEmbeddings[offset + dimension] * imageEmbedding[dimension];
    }

    bestScore = Math.max(bestScore, score);
  }

  return bestScore;
}

/** 加载模型并执行文字搜图测试。 */
async function main(): Promise<void> {
  // const target_iamge_dir = "D:\\pic\\贴吧表情"
  const target_iamge_dir = "D:\\pic\\APP图标";
  const DEFAULT_IMAGES = await listImageFiles(target_iamge_dir);
  console.log("找到的图片路径：\n", DEFAULT_IMAGES);

  const [query = "a cat", ...imageInputs] = process.argv.slice(2);
  const images = imageInputs.length > 0 ? imageInputs : DEFAULT_IMAGES;
  const localModelDir = process.env.CLIP_LOCAL_MODEL_DIR;

  if (localModelDir) {
    env.localModelPath = path.resolve(localModelDir);
    env.allowRemoteModels = false;
    console.log(`Using local model directory: ${env.localModelPath}`);
  }

  console.log(
    `Loading multilingual text/image models (${MODEL_DTYPE})...`,
  );
  const tokenizer = await AutoTokenizer.from_pretrained(TEXT_MODEL_ID);
  const processor = await AutoProcessor.from_pretrained(IMAGE_MODEL_ID);
  const textModel = await AutoModel.from_pretrained(TEXT_MODEL_ID, {
    dtype: MODEL_DTYPE,
  });
  const visionModel = await CLIPVisionModelWithProjection.from_pretrained(
    IMAGE_MODEL_ID,
    {
      dtype: MODEL_DTYPE,
    },
  );
  const queryPrompts = buildQueryPrompts(query);
  const textEmbeddings = normalizeBatchEmbeddings(
    await encodeText(textModel, tokenizer, queryPrompts),
    queryPrompts.length,
  );
  const embeddingDimension = textEmbeddings.length / queryPrompts.length;

  if (embeddingDimension !== 512) {
    throw new Error(`Unexpected text embedding dimension: ${embeddingDimension}`);
  }

  const results: SearchResult[] = [];

  for (const imageInput of images) {
    const image = await RawImage.read(imageInput);
    const imageInputs = await processor(image);
    const output = await visionModel(imageInputs);
    const imageEmbedding = normalizeEmbedding(
      output.image_embeds.data as Float32Array,
    );

    results.push({
      image: imageInput,
      score: bestPromptSimilarity(
        textEmbeddings,
        imageEmbedding,
        queryPrompts.length,
      ),
    });
  }

  results.sort((a, b) => b.score - a.score);

  console.log(`\nQuery: ${query}`);
  for (const [index, result] of results.entries()) {
    console.log(`${index + 1}. ${result.score.toFixed(4)}  ${result.image}`);
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
