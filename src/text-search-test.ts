import {
  AutoProcessor,
  AutoTokenizer,
  AutoModel,
  CLIPVisionModelWithProjection,
  RawImage,
  env,
} from "@huggingface/transformers";
import path from "node:path";

const TEXT_MODEL_ID = "aurantium/clip-ViT-B-32-multilingual-v1";
const IMAGE_MODEL_ID = "Xenova/clip-vit-base-patch32";
// q8 is more compatible with Windows/Node CPU than q4f16.
const MODEL_DTYPE = "q8" as const;

const target_iamge_dir = 'C:\\Users\\lqd\\Pictures\\人物头像'

const DEFAULT_IMAGES = [
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083547.3526964.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083548.1205997.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083549.0334692.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083549.7797651.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083550.4476266.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083551.1313775.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083551.989999.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083553.2826097.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083554.0878131.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083554.628135.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083555.3762112.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083556.1287634.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083557.1500301.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083558.9344423.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083560.7152925.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083563.4220486.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083565.2622285.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083566.8376098.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083568.338397.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083569.805676.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083571.5758924.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083573.0768437.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083574.9569695.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083576.3995397.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083577.349779.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083578.1625156.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083579.1698403.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083579.897763.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083580.5390172.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083581.102379.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083582.0465648.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083582.5817785.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083583.589678.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083584.4873254.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083585.243033.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083585.8494992.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083586.6562507.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083587.455273.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083588.0397224.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083588.89094.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083589.5913823.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083590.156031.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083590.900838.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083591.460178.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083592.2239852.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083593.0021806.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083593.6453397.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083594.3196754.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083595.3683307.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083596.0705004.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083596.8784013.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083597.6680672.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083598.4135208.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083599.091833.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083599.8067765.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083600.4195392.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083601.0918105.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083601.8029332.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083603.8889084.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083605.5156004.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083607.2297742.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083608.5175564.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083609.844081.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083611.0175157.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083612.5458927.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083613.983868.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083615.103027.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083616.3550978.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083617.539451.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083618.7819178.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083619.927503.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083621.109864.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083622.2339492.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083623.0576499.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083623.8737974.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083624.5411413.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083625.1926498.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083625.8877118.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083626.4603972.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083627.2802193.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083628.0637496.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083629.0227528.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083629.6261458.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083630.5623307.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083631.1350155.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083631.9487486.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083632.7005272.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083633.6081743.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083634.4457269.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083635.047896.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083635.8171709.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083636.5840626.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083637.1329677.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083637.7732847.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083638.6479962.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083639.234799.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083640.052023.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083640.7574675.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083641.3229992.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083641.9118354.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083642.6632652.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083643.214961.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083644.044582.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083644.803975.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083645.4749627.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083646.0418031.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083646.782637.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083647.285311.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083647.9914114.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083648.6477678.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083649.3235657.jpeg",
"C:\\Users\\lqd\\Pictures\\人物头像\\APP图标\\1729083650.2157767.jpeg"
];

type SearchResult = {
  image: string;
  score: number;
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

  return [
    query,
    `一个${query}的表情包`,
    `一张表达${query}情绪的图片`,
  ];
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

/** 对向量执行 L2 归一化，便于使用点积计算余弦相似度。 */
function normalizeEmbedding(embedding: Float32Array): Float32Array {
  let squaredNorm = 0;
  for (const value of embedding) {
    squaredNorm += value ** 2;
  }

  const norm = Math.sqrt(squaredNorm);
  return embedding.map((value) => value / norm);
}

/** 计算多条文本提示与图片向量的平均余弦相似度。 */
function averageSimilarity(
  textEmbeddings: Float32Array,
  imageEmbedding: Float32Array,
  promptCount: number,
): number {
  const embeddingDimension = imageEmbedding.length;
  let score = 0;

  for (let prompt = 0; prompt < promptCount; prompt += 1) {
    const offset = prompt * embeddingDimension;
    for (let dimension = 0; dimension < embeddingDimension; dimension += 1) {
      score += textEmbeddings[offset + dimension] * imageEmbedding[dimension];
    }
  }

  return score / promptCount;
}

/** 加载模型并执行文字搜图测试。 */
async function main(): Promise<void> {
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
  const textEmbeddings = normalizeEmbedding(
    await encodeText(textModel, tokenizer, queryPrompts),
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
      score: averageSimilarity(textEmbeddings, imageEmbedding, queryPrompts.length),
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
