import fs from "node:fs";
import path from "node:path";

import { db } from "./db.js";
import {
  embedImage,
  embedText,
  embedTexts,
} from "./embedding.js";
import { segmentQuery } from "./query-segmentation.js";

export type SearchWeights = {
  // Name/image balance inside the vector channel.
  a1: number;
  // Vector/keyword balance in the final score.
  a: number;
};

export const DEFAULT_SEARCH_WEIGHTS: SearchWeights = {
  a1: 0.3,
  a: 0.05,
};

let searchWeights = {
  ...DEFAULT_SEARCH_WEIGHTS,
};

function vectorToBuffer(
  vector: number[],
): Buffer {
  const array =
    new Float32Array(vector);

  return Buffer.from(
    array.buffer,
  );
}

function bufferToVector(
  buffer: Buffer,
): number[] {
  const copy = buffer.buffer.slice(
    buffer.byteOffset,
    buffer.byteOffset +
      buffer.byteLength,
  );

  return Array.from(
    new Float32Array(copy),
  );
}

export function deleteImage(
  id: number,
) {
  const row = db.prepare(`
    SELECT
      id,
      image_path
    FROM images
    WHERE id = ?
  `).get(id) as
    | {
        id: number;
        image_path: string;
      }
    | undefined;

  if (!row) {
    return {
      success: false,
      message: "Image not found",
    };
  }

  // 先删除数据库记录
  const result = db.prepare(`
    DELETE FROM images
    WHERE id = ?
  `).run(id);

  // 再删除本地图片
  if (
    fs.existsSync(
      row.image_path,
    )
  ) {
    fs.unlinkSync(
      row.image_path,
    );
  }

  return {
    success:
      result.changes > 0,
    id,
  };
}

// Delete every image record and the corresponding local image files.
export function deletedAllImage() {
  const rows = db.prepare(`
    SELECT
      image_path
    FROM images
  `).all() as Array<{
    image_path: string;
  }>;

  // Remove database records first, following the behavior of deleteImage().
  const result = db.prepare(`
    DELETE FROM images
  `).run();

  const failedFiles: string[] = [];

  for (const row of rows) {
    try {
      if (fs.existsSync(row.image_path)) {
        fs.unlinkSync(row.image_path);
      }
    } catch {
      failedFiles.push(row.image_path);
    }
  }

  return {
    success: failedFiles.length === 0,
    deletedCount: result.changes,
    failedFiles,
  };
}

export async function addImage(
  sourcePath: string,
  name?: string,
  options: {
    category?: string;
    originalFilename?: string;
  } = {},
) {
  fs.mkdirSync(
    "./data/images",
    {
      recursive: true,
    },
  );

  const extension =
    path.extname(sourcePath);

  const originalFilename =
    options.originalFilename ??
    path.basename(sourcePath);

  const displayName =
    name?.trim() ||
    deriveNameFromFilename(originalFilename);

  const category =
    options.category ??
    deriveCategory(
      displayName,
      originalFilename,
      sourcePath,
    );

  const targetName =
    `${Date.now()}${extension}`;

  const targetPath =
    path.join(
      "./data/images",
      targetName,
    );

  fs.copyFileSync(
    sourcePath,
    targetPath,
  );

  console.log("Embedding image and name...");

  let imageEmbedding: number[];
  let nameEmbedding: number[];

  try {
    [imageEmbedding, nameEmbedding] = await Promise.all([
      embedImage(targetPath),
      embedText(displayName),
    ]);
  } catch (error) {
    if (fs.existsSync(targetPath)) {
      fs.unlinkSync(targetPath);
    }
    throw error;
  }

  const result = db.prepare(`
    INSERT INTO images (
      original_filename,
      name,
      category,
      image_path,
      embedding,
      image_embedding,
      name_embedding
    )
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `).run(
    originalFilename,
    displayName,
    category,
    targetPath,
    vectorToBuffer(imageEmbedding),
    vectorToBuffer(imageEmbedding),
    vectorToBuffer(nameEmbedding),
  );

  console.log(
    `Added image: ${displayName}`,
  );

  return {
    id: Number(
      result.lastInsertRowid,
    ),

    name: displayName,

    category,

    originalFilename,

    imagePath: targetPath,
  };
}

function deriveNameFromFilename(
  originalFilename: string,
): string {
  const basename =
    path.parse(originalFilename).name;

  return basename
    .split("_")
    .at(-1)
    ?.trim() || basename;
}

function deriveCategory(
  name: string,
  originalFilename: string,
  sourcePath: string,
): string {
  const namePrefix =
    name.split("-")[0]?.trim();

  if (namePrefix && /^[a-z0-9]+$/i.test(namePrefix)) {
    return namePrefix.toLocaleLowerCase();
  }

  const filenamePrefix =
    path.parse(originalFilename).name
      .split("_")[0]
      ?.trim();

  if (filenamePrefix && !/^\d+$/.test(filenamePrefix)) {
    return filenamePrefix;
  }

  const parentDirectory =
    path.basename(path.dirname(sourcePath)).trim();

  return parentDirectory || filenamePrefix || "unknown";
}

export function setSearchWeights(
  weights: SearchWeights,
): void {
  if (
    weights.a1 < 0 ||
    weights.a1 > 1 ||
    weights.a < 0 ||
    weights.a > 1
  ) {
    throw new Error("Search weights must be between 0 and 1");
  }

  searchWeights = {
    a1: weights.a1,
    a: weights.a,
  };
}

export function getSearchWeights(): SearchWeights {
  return {
    ...searchWeights,
  };
}

function cosineSimilarity(
  a: number[],
  b: number[],
): number {
  if (a.length === 0 || a.length !== b.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (
    let i = 0;
    i < a.length;
    i++
  ) {
    dot += a[i] * b[i];

    normA += a[i] * a[i];

    normB += b[i] * b[i];
  }

  const cosine = dot / (
    Math.sqrt(normA) *
    Math.sqrt(normB)
  );

  if (!Number.isFinite(cosine)) {
    return 0;
  }

  // Cosine is [-1, 1]; all fusion inputs must be [0, 1].
  return Math.max(
    0,
    Math.min(1, (cosine + 1) / 2),
  );
}

function normalizeSearchText(
  value: string,
): string {
  return value
    .normalize("NFKC")
    .toLocaleLowerCase("zh-CN");
}

function hasChineseOverlap(
  keyword: string,
  name: string,
): boolean {
  if (keyword.length < 3) {
    return false;
  }

  const maxLength = Math.min(
    3,
    keyword.length - 1,
  );

  for (
    let length = maxLength;
    length >= 2;
    length -= 1
  ) {
    for (
      let start = 0;
      start + length <= keyword.length;
      start += 1
    ) {
      if (
        name.includes(
          keyword.slice(start, start + length),
        )
      ) {
        return true;
      }
    }
  }

  return false;
}

function keywordScore(
  keywords: string[],
  name: string,
): {
  score: number;
  matchedKeywords: string[];
} {
  const normalizedName =
    normalizeSearchText(name);

  const normalizedKeywords = [
    ...new Set(
      keywords
        .map(normalizeSearchText)
        .filter(Boolean),
    ),
  ];

  if (normalizedKeywords.length === 0) {
    return {
      score: 0,
      matchedKeywords: [],
    };
  }

  const matchedKeywords =
    normalizedKeywords.filter((keyword) =>
      normalizedName.includes(keyword) ||
      (/^\p{Script=Han}+$/u.test(keyword) &&
        hasChineseOverlap(keyword, normalizedName)),
    );

  return {
    score:
      matchedKeywords.length /
      normalizedKeywords.length,
    matchedKeywords,
  };
}

type ImageRow = {
  id: number;
  original_filename: string;
  name: string;
  category: string;
  image_path: string;
  image_embedding: Buffer | null;
  name_embedding: Buffer | null;
};

function loadImageRows(): ImageRow[] {
  return db.prepare(`
    SELECT
      id,
      COALESCE(original_filename, name) AS original_filename,
      name,
      COALESCE(category, 'unknown') AS category,
      image_path,
      COALESCE(image_embedding, embedding) AS image_embedding,
      name_embedding
    FROM images
  `).all() as ImageRow[];
}

function buildPreparedItems(
  rows: ImageRow[],
  queryVector: number[],
  keywords: string[],
): PreparedSearchItem[] {
  return rows.map((row) => {
    const imageVector = row.image_embedding
      ? bufferToVector(row.image_embedding)
      : [];
    const nameVector = row.name_embedding
      ? bufferToVector(row.name_embedding)
      : [];

    const imageScore = cosineSimilarity(
      queryVector,
      imageVector,
    );
    const nameScore = cosineSimilarity(
      queryVector,
      nameVector,
    );
    const keyword = keywordScore(
      keywords,
      row.name,
    );

    return {
      id: row.id,
      originalFilename: row.original_filename,
      name: row.name,
      category: row.category,
      imagePath: row.image_path,
      nameScore,
      imageScore,
      keywordScore: keyword.score,
      matchedKeywords: keyword.matchedKeywords,
    };
  });
}

export function searchByName(
  query: string,
) {
  const rows = db.prepare(`
    SELECT
      id,
      original_filename,
      name,
      category,
      image_path
    FROM images
    WHERE
      LOWER(name)
      LIKE
      '%' || LOWER(?) || '%'
  `).all(query);

  return rows;
}
export async function searchByText(
  query: string,
  topK = 8,
) {
  const queryVector =
    await embedText(query);

  const rows = loadImageRows();

  const results = rows.map(
    row => {
      const imageVector =
        bufferToVector(
          row.image_embedding ?? Buffer.alloc(0),
        );

      const score =
        cosineSimilarity(
          queryVector,
          imageVector,
        );

      return {
        id: row.id,
        originalFilename:
          row.original_filename,
        name: row.name,
        category: row.category,
        imagePath:
          row.image_path,
        score,
      };
    },
  );

  results.sort(
    (a, b) =>
      b.score - a.score,
  );

  return results.slice(
    0,
    topK,
  );
}
export type PreparedSearchItem = {
  id: number;
  originalFilename: string;
  name: string;
  category: string;
  imagePath: string;
  nameScore: number;
  imageScore: number;
  keywordScore: number;
  matchedKeywords: string[];
};

export type PreparedSearch = {
  items: PreparedSearchItem[];
};

export type SearchResult = {
  id: number;
  originalFilename: string;
  name: string;
  category: string;
  imagePath: string;
  score: number;
  scores: {
    name: number;
    image: number;
    vector: number;
    keyword: number;
  };
  matchedKeywords: string[];
};

/** Prepare all channel scores for one query. Model work happens only here. */
export async function prepareSearch(
  query: string,
): Promise<PreparedSearch> {
  const rows = loadImageRows();

  if (rows.length === 0) {
    return { items: [] };
  }

  // The query is embedded exactly once and reused by both vector channels.
  const [queryVector, keywords] =
    await Promise.all([
      embedText(query),
      segmentQuery(query),
    ]);

  return {
    items: buildPreparedItems(
      rows,
      queryVector,
      keywords,
    ),
  };
}

/** Prepare many queries with one batched text-model call for evaluation. */
export async function prepareSearchBatch(
  queries: string[],
): Promise<PreparedSearch[]> {
  const rows = loadImageRows();

  if (rows.length === 0) {
    return queries.map(() => ({ items: [] }));
  }

  const queryVectors: number[][] = [];
  const batchSize = 32;

  for (
    let offset = 0;
    offset < queries.length;
    offset += batchSize
  ) {
    queryVectors.push(...await embedTexts(
      queries.slice(offset, offset + batchSize),
    ));
  }
  const keywordLists: string[][] = [];

  // ONNX pipelines are shared singletons; keep their calls sequential so
  // evaluation cannot overwhelm one runtime session with 400 requests.
  for (const query of queries) {
    keywordLists.push(await segmentQuery(query));
  }

  return queries.map((_, index) => ({
    items: buildPreparedItems(
      rows,
      queryVectors[index],
      keywordLists[index],
    ),
  }));
}

/** Rank prepared scores using the two constrained hybrid weights. */
export function rankPreparedSearch(
  prepared: PreparedSearch,
  weights: SearchWeights = searchWeights,
  topK = 8,
): SearchResult[] {
  const results = prepared.items.map((item) => {
    const vectorScore =
      weights.a1 * item.nameScore +
      (1 - weights.a1) * item.imageScore;
    const finalScore =
      weights.a * vectorScore +
      (1 - weights.a) * item.keywordScore;

    return {
      id: item.id,
      originalFilename: item.originalFilename,
      name: item.name,
      category: item.category,
      imagePath: item.imagePath,
      score: finalScore,
      scores: {
        name: item.nameScore,
        image: item.imageScore,
        vector: vectorScore,
        keyword: item.keywordScore,
      },
      matchedKeywords: item.matchedKeywords,
    };
  });

  results.sort((left, right) =>
    right.score - left.score ||
    right.scores.keyword - left.scores.keyword ||
    left.id - right.id,
  );

  return results.slice(0, topK);
}

export async function search(
  query: string,
  topK = 8,
  weights: SearchWeights = searchWeights,
) {
  const prepared = await prepareSearch(query);

  return {
    mode: "hybrid",
    results: rankPreparedSearch(
      prepared,
      weights,
      topK,
    ),
  };
}
