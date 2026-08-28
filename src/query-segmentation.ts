import { pipeline } from "@huggingface/transformers";

const SEGMENTATION_MODEL_ID =
  "Xenova/bert-base-chinese-ws";

const STOP_WORDS = new Set([
  "请",
  "帮",
  "我",
  "找",
  "搜索",
  "查询",
  "想要",
  "给我",
  "一个",
  "一张",
  "相关",
  "关于",
  "的",
  "表情包",
  "图片",
  "图",
  "看看",
  "一下",
]);

let segmenter: any = null;
let segmenterInitPromise: Promise<void> | null = null;

async function initSegmenter() {
  if (segmenter) {
    return;
  }

  if (segmenterInitPromise) {
    return segmenterInitPromise;
  }

  segmenterInitPromise = (async () => {
    console.log("Loading Chinese word segmenter...");
    segmenter = await pipeline(
      "token-classification",
      SEGMENTATION_MODEL_ID,
      {
        dtype: "q8",
      },
    );
    console.log("Chinese word segmenter loaded");
  })().catch((error) => {
    segmenterInitPromise = null;
    throw error;
  });

  return segmenterInitPromise;
}

function normalizeToken(token: string): string {
  return token
    .normalize("NFKC")
    .toLocaleLowerCase("zh-CN")
    .trim();
}

function isChineseSpan(value: string): boolean {
  return /^\p{Script=Han}+$/u.test(value);
}

async function segmentChineseSpan(span: string): Promise<string[]> {
  const output = await segmenter(span) as Array<{
    entity?: string;
    word?: string;
    score?: number;
  }>;

  const words: string[] = [];
  let current = "";

  for (const item of output) {
    const word = (item.word ?? "")
      .replace(/^##/, "");
    const entity = (item.entity ?? "")
      .toUpperCase();

    if (!word) {
      continue;
    }

    if (entity.includes("B") && current) {
      words.push(current);
      current = "";
    }

    current += word;

    if (entity.includes("S") || entity.includes("E")) {
      words.push(current);
      current = "";
    }
  }

  if (current) {
    words.push(current);
  }

  return words;
}

/**
 * Split a query with ML for Chinese spans while keeping identifiers such as
 * model names, versions and hyphenated English strings intact.
 */
export async function segmentQuery(query: string): Promise<string[]> {
  const normalizedQuery = query.normalize("NFKC");
  const pieces = normalizedQuery.match(
    /[\p{Script=Han}]+|[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*/gu,
  ) ?? [];

  if (pieces.length === 0) {
    return [];
  }

  await initSegmenter();

  const tokens: string[] = [];

  for (const piece of pieces) {
    if (isChineseSpan(piece)) {
      tokens.push(...await segmentChineseSpan(piece));
    } else {
      tokens.push(piece);
    }
  }

  return [...new Set(
    tokens
      .map(normalizeToken)
      .filter((token) =>
        token.length > 0 && !STOP_WORDS.has(token),
      ),
  )];
}

