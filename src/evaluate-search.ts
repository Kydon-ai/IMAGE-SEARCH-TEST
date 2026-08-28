import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";

import { db } from "./db.js";
import {
  DEFAULT_SEARCH_WEIGHTS,
  prepareSearch,
  prepareSearchBatch,
  rankPreparedSearch,
  type PreparedSearch,
  type SearchResult,
  type SearchWeights,
} from "./image-service.js";

const QUERY_COUNT_PER_SPLIT = 200;
const TOP_K = 8;
const QUERY_TYPES = [
  "exact",
  "keyword",
  "semantic",
  "natural-language",
  "partial",
  "noisy",
] as const;

type QueryType = (typeof QUERY_TYPES)[number];
type Split = "train" | "test";

type QueryRecord = {
  query: string;
  ground_truth_filename: string;
  category: string;
  query_type: QueryType;
  split: Split;
  source_id: number;
};

type DatasetRow = {
  id: number;
  original_filename: string;
  name: string;
  category: string;
  image_path: string;
  image_embedding: Buffer | null;
  name_embedding: Buffer | null;
};

type PreparedQuery = {
  query: QueryRecord;
  prepared: PreparedSearch;
  latencyMs: number;
};

type AggregateMetrics = {
  count: number;
  hitAt1: number;
  hitAt3: number;
  hitAt5: number;
  recallAt8: number;
  mrr: number;
};

function stableRandom(seed: number): () => number {
  let state = seed >>> 0;

  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function shuffle<T>(values: T[], seed: number): T[] {
  const result = [...values];
  const random = stableRandom(seed);

  for (let index = result.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1));
    [result[index], result[swapIndex]] = [
      result[swapIndex],
      result[index],
    ];
  }

  return result;
}

function allocateByProportion(
  rows: DatasetRow[],
  requested: number,
): Map<string, number> {
  const counts = new Map<string, number>();

  for (const row of rows) {
    counts.set(
      row.category,
      (counts.get(row.category) ?? 0) + 1,
    );
  }

  const total = rows.length;
  const allocations = [...counts.entries()].map(
    ([category, count]) => {
      const exact = requested * count / total;
      return {
        category,
        count,
        value: Math.floor(exact),
        remainder: exact - Math.floor(exact),
      };
    },
  );

  let assigned = allocations.reduce(
    (sum, item) => sum + item.value,
    0,
  );

  allocations.sort((left, right) =>
    right.remainder - left.remainder ||
    left.category.localeCompare(right.category),
  );

  for (const item of allocations) {
    if (assigned >= requested) {
      break;
    }
    item.value += 1;
    assigned += 1;
  }

  return new Map(
    allocations.map((item) => [item.category, item.value]),
  );
}

function stratifiedPair(
  rows: DatasetRow[],
  requested: number,
): {
  train: DatasetRow[];
  test: DatasetRow[];
} {
  const allocations = allocateByProportion(
    rows,
    requested,
  );
  const byCategory = new Map<string, DatasetRow[]>();

  for (const row of rows) {
    const group = byCategory.get(row.category) ?? [];
    group.push(row);
    byCategory.set(row.category, group);
  }

  const train: DatasetRow[] = [];
  const test: DatasetRow[] = [];

  for (const [category, group] of byCategory) {
    const quota = allocations.get(category) ?? 0;
    const selected = shuffle(
      group,
      category.length * 97 + group.length * 13,
    );

    if (selected.length < quota * 2) {
      throw new Error(
        `Category ${category} has only ${selected.length} rows; ` +
        `cannot create two disjoint samples of ${quota}`,
      );
    }

    train.push(...selected.slice(0, quota));
    test.push(...selected.slice(quota, quota * 2));
  }

  return {
    train: shuffle(train, 20250829),
    test: shuffle(test, 20250830),
  };
}

function filenameReference(
  filename: string,
  fallbackName: string,
): string {
  const basename = path.parse(filename).name;
  const parts = basename
    .split("_")
    .map((part) => part.trim())
    .filter(Boolean);

  let reference = parts.at(-1) ?? fallbackName;

  // A generated filename may end in `_unknown`; use the preceding semantic
  // part for that query while retaining the full filename as ground truth.
  if (
    reference.toLocaleLowerCase("en-US") === "unknown" &&
    parts.length > 1
  ) {
    reference = parts.at(-2) ?? reference;
  }

  return reference.replace(/[-_]+/g, " ").trim();
}

function makeQuery(
  reference: string,
  queryType: QueryType,
): string {
  const compact = reference.replace(/\s+/g, "");
  const partial = compact.length > 4
    ? compact.slice(0, Math.ceil(compact.length * 0.6))
    : compact.slice(0, Math.max(1, compact.length - 1));
  const noisy = compact.length > 2
    ? compact.slice(0, -1)
    : compact;

  switch (queryType) {
    case "exact":
      return reference;
    case "keyword":
      return reference;
    case "semantic":
      return `一张${compact}的表情图片`;
    case "natural-language":
      return `请帮我找${compact}相关的表情包`;
    case "partial":
      return partial;
    case "noisy":
      return noisy;
  }
}

function generateQueries(
  rows: DatasetRow[],
  split: Split,
): QueryRecord[] {
  return rows.map((row, index) => {
    const queryType = QUERY_TYPES[index % QUERY_TYPES.length];
    const reference = filenameReference(
      row.original_filename,
      row.name,
    );

    return {
      query: makeQuery(reference, queryType),
      ground_truth_filename: row.original_filename,
      category: row.category,
      query_type: queryType,
      split,
      source_id: row.id,
    };
  });
}

function percentile(values: number[], value: number): number {
  if (values.length === 0) {
    return 0;
  }

  const sorted = [...values].sort((left, right) => left - right);
  const index = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil(value * sorted.length) - 1),
  );

  return sorted[index];
}

function aggregateMetrics(
  preparedQueries: PreparedQuery[],
  weights: SearchWeights,
): AggregateMetrics {
  let hitAt1 = 0;
  let hitAt3 = 0;
  let hitAt5 = 0;
  let recallAt8 = 0;
  let mrr = 0;

  for (const item of preparedQueries) {
    const results = rankPreparedSearch(
      item.prepared,
      weights,
      TOP_K,
    );
    const rank = results.findIndex((result) =>
      result.originalFilename ===
      item.query.ground_truth_filename,
    );

    if (rank === 0) hitAt1 += 1;
    if (rank >= 0 && rank < 3) hitAt3 += 1;
    if (rank >= 0 && rank < 5) hitAt5 += 1;
    if (rank >= 0) {
      recallAt8 += 1;
      mrr += 1 / (rank + 1);
    }
  }

  const count = preparedQueries.length;

  return {
    count,
    hitAt1: count ? hitAt1 / count : 0,
    hitAt3: count ? hitAt3 / count : 0,
    hitAt5: count ? hitAt5 / count : 0,
    recallAt8: count ? recallAt8 / count : 0,
    mrr: count ? mrr / count : 0,
  };
}

function groupedMetrics(
  preparedQueries: PreparedQuery[],
  weights: SearchWeights,
  field: "category" | "query_type",
): Record<string, AggregateMetrics> {
  const groups = new Map<string, PreparedQuery[]>();

  for (const item of preparedQueries) {
    const key = item.query[field];
    const group = groups.get(key) ?? [];
    group.push(item);
    groups.set(key, group);
  }

  return Object.fromEntries(
    [...groups.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, group]) => [
        key,
        aggregateMetrics(group, weights),
      ]),
  );
}

function latencyMetrics(
  preparedQueries: PreparedQuery[],
) {
  const values = preparedQueries
    .map((item) => item.latencyMs)
    .filter((value) => Number.isFinite(value));
  const mean = values.length
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : 0;

  return {
    count: values.length,
    meanMs: mean,
    p50Ms: percentile(values, 0.5),
    p95Ms: percentile(values, 0.95),
    maxMs: values.length ? Math.max(...values) : 0,
  };
}

function gridValues(): number[] {
  return Array.from(
    { length: 21 },
    (_, index) => index / 20,
  );
}

async function prepareQueries(
  queries: QueryRecord[],
): Promise<PreparedQuery[]> {
  const results = await prepareSearchBatch(
    queries.map((query) => query.query),
  );

  // Batch encoding keeps the 441-weight experiment fast. The latency field
  // is sampled with real single-query warm calls below.
  const latencySamples = new Map<number, number>();
  const sampleIndexes = new Set(
    queries.map((_, index) => index).filter((index) =>
      index % 20 === 0,
    ),
  );

  for (const index of sampleIndexes) {
    const started = performance.now();
    await prepareSearch(queries[index].query);
    latencySamples.set(index, performance.now() - started);

    console.log(
      `Measured warm-query latency: ${latencySamples.size}/${sampleIndexes.size}`,
    );
  }

  return queries.map((query, index) => ({
    query,
    prepared: results[index],
    latencyMs: latencySamples.get(index) ?? Number.NaN,
  }));
}

function tuneWeights(
  train: PreparedQuery[],
  latency: ReturnType<typeof latencyMetrics>,
) {
  const candidates: Array<{
    weights: SearchWeights;
    metrics: AggregateMetrics;
    qualifies: boolean;
  }> = [];

  for (const a1 of gridValues()) {
    for (const a of gridValues()) {
      const weights = {
        a1: Number(a1.toFixed(2)),
        a: Number(a.toFixed(2)),
      };
      const metrics = aggregateMetrics(train, weights);

      candidates.push({
        weights,
        metrics,
        qualifies:
          metrics.recallAt8 >= 0.95 &&
          latency.p95Ms < 3000,
      });
    }
  }

  const qualifying = candidates.filter(
    (candidate) => candidate.qualifies,
  );
  const pool = qualifying.length > 0
    ? qualifying
    : candidates;

  pool.sort((left, right) => {
    if (qualifying.length === 0) {
      return right.metrics.recallAt8 - left.metrics.recallAt8 ||
        right.metrics.mrr - left.metrics.mrr;
    }

    return right.metrics.mrr - left.metrics.mrr ||
      right.metrics.recallAt8 - left.metrics.recallAt8 ||
      left.weights.a1 - right.weights.a1 ||
      left.weights.a - right.weights.a;
  });

  return {
    selected: pool[0],
    qualifyingCount: qualifying.length,
    totalCandidates: candidates.length,
  };
}

function dataScale(rows: DatasetRow[]) {
  const fileSizes = rows
    .map((row) => {
      try {
        return fs.statSync(row.image_path).size;
      } catch {
        return 0;
      }
    })
    .filter((size) => size > 0);
  const embeddingBytes = rows.find(
    (row) => row.image_embedding,
  )?.image_embedding?.byteLength ?? 0;

  return {
    imageCount: rows.length,
    categoryCounts: Object.fromEntries(
      [...new Set(rows.map((row) => row.category))]
        .sort()
        .map((category) => [
          category,
          rows.filter((row) => row.category === category).length,
        ]),
    ),
    averageImageBytes: fileSizes.length
      ? fileSizes.reduce((sum, size) => sum + size, 0) /
        fileSizes.length
      : 0,
    embeddingDimension: embeddingBytes / Float32Array.BYTES_PER_ELEMENT,
    cpu: os.cpus()[0]?.model ?? "unknown",
    node: process.version,
    vectorBackend: "JavaScript brute-force over SQLite rows",
    sqliteVec: "not used",
  };
}

function worstCases(
  preparedQueries: PreparedQuery[],
  weights: SearchWeights,
) {
  return preparedQueries
    .map((item) => {
      const results = rankPreparedSearch(
        item.prepared,
        weights,
        TOP_K,
      );
      const rank = results.findIndex((result) =>
        result.originalFilename ===
        item.query.ground_truth_filename,
      );

      return {
        ...item.query,
        rank: rank < 0 ? null : rank + 1,
        top8: results.map((result: SearchResult) => ({
          id: result.id,
          original_filename: result.originalFilename,
          score: result.score,
        })),
      };
    })
    .sort((left, right) =>
      (left.rank ?? TOP_K + 1) - (right.rank ?? TOP_K + 1),
    )
    .slice(-20);
}

async function main() {
  const rows = db.prepare(`
    SELECT
      id,
      COALESCE(original_filename, name) AS original_filename,
      name,
      COALESCE(category, 'unknown') AS category,
      image_path,
      COALESCE(image_embedding, embedding) AS image_embedding,
      name_embedding
    FROM images
    ORDER BY id
  `).all() as DatasetRow[];

  if (rows.length < QUERY_COUNT_PER_SPLIT * 2) {
    throw new Error(
      `At least ${QUERY_COUNT_PER_SPLIT * 2} indexed images are required; ` +
      `found ${rows.length}`,
    );
  }

  if (rows.some((row) => !row.name_embedding)) {
    throw new Error(
      "Some name embeddings are missing. Run npm run index:names first.",
    );
  }

  const selected = stratifiedPair(
    rows,
    QUERY_COUNT_PER_SPLIT,
  );
  const queries = [
    ...generateQueries(selected.train, "train"),
    ...generateQueries(selected.test, "test"),
  ];

  fs.mkdirSync("data", { recursive: true });
  fs.writeFileSync(
    path.join("data", "evaluation-queries.json"),
    JSON.stringify(queries, null, 2),
    "utf8",
  );

  // Warm up model and tokenizer before starting the latency clock.
  await prepareSearch("预热查询");
  const preparedQueries = await prepareQueries(queries);
  const train = preparedQueries.filter(
    (item) => item.query.split === "train",
  );
  const test = preparedQueries.filter(
    (item) => item.query.split === "test",
  );
  const allLatency = latencyMetrics(preparedQueries);
  const tuning = tuneWeights(train, latencyMetrics(train));
  const selectedWeights = tuning.selected.weights;

  const report = {
    generatedAt: new Date().toISOString(),
    queryGeneration: {
      total: queries.length,
      train: train.length,
      test: test.length,
      queryTypes: QUERY_TYPES,
      sampling: "stratified by category, disjoint train/test targets",
      reference: "last underscore-separated filename part",
      latencyMeasurement:
        "20 evenly spaced warm single-query samples; model download/load excluded",
    },
    dataScale: dataScale(rows),
    weights: {
      constraints: "a2 = 1 - a1; b = 1 - a",
      initial: DEFAULT_SEARCH_WEIGHTS,
      selectedFromTrain: selectedWeights,
      grid: {
        a1: "0.00..1.00 step 0.05",
        a: "0.00..1.00 step 0.05",
        candidates: tuning.totalCandidates,
        qualifyingCandidates: tuning.qualifyingCount,
      },
    },
    train: {
      metrics: aggregateMetrics(train, selectedWeights),
      byCategory: groupedMetrics(train, selectedWeights, "category"),
      byQueryType: groupedMetrics(train, selectedWeights, "query_type"),
      latency: latencyMetrics(train),
    },
    test: {
      metrics: aggregateMetrics(test, selectedWeights),
      byCategory: groupedMetrics(test, selectedWeights, "category"),
      byQueryType: groupedMetrics(test, selectedWeights, "query_type"),
      latency: latencyMetrics(test),
    },
    allLatency,
    requirement: {
      recallAt8Pass:
        aggregateMetrics(test, selectedWeights).recallAt8 >= 0.95,
      meanLatencyPass: allLatency.meanMs <= 3000,
      p95LatencyPass: allLatency.p95Ms < 3000,
    },
    worstTestCases: worstCases(test, selectedWeights),
  };

  fs.writeFileSync(
    path.join("data", "evaluation-report.json"),
    JSON.stringify(report, null, 2),
    "utf8",
  );

  console.log(JSON.stringify({
    selectedWeights,
    train: report.train.metrics,
    test: report.test.metrics,
    latency: report.allLatency,
    requirement: report.requirement,
    report: "data/evaluation-report.json",
  }, null, 2));

  db.close();
}

main().catch((error) => {
  console.error(error);
  db.close();
  process.exitCode = 1;
});
