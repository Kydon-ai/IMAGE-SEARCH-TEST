import {
    AutoModel,
  AutoProcessor,
  AutoTokenizer,
  CLIPVisionModelWithProjection,
  RawImage,
} from "@huggingface/transformers";


const TEXT_MODEL_ID = "aurantium/clip-ViT-B-32-multilingual-v1";
const IMAGE_MODEL_ID = "Xenova/clip-vit-base-patch32";

const TEXT_MODEL_DTYPE = "q8" as const;

// Load the model components lazily and reuse them for subsequent requests.
// The concrete Transformers.js types are complex, so they are kept as any for now.
let tokenizer: any = null;
let processor: any = null;

let textModel: any = null;
let visionModel: any = null;
let textInitPromise: Promise<void> | null = null;
let visionInitPromise: Promise<void> | null = null;

/**
 * Initialize the CLIP text components.
 *
 * Initialization is intentionally cached because loading the model files is
 * expensive and the same components can be reused for the whole process.
 */
async function initTextModel() {
  // All components are ready, so no initialization is needed.
  if (tokenizer && textModel) {
    return;
  }

  if (textInitPromise) {
    return textInitPromise;
  }

  textInitPromise = (async () => {
    console.log("Loading CLIP text model...");

    // Convert text into the token sequence expected by the model.
    tokenizer =
      await AutoTokenizer.from_pretrained(
        TEXT_MODEL_ID,
      );

    // The projection layer maps text features into CLIP's shared vector space.
    textModel =
      await AutoModel.from_pretrained(TEXT_MODEL_ID,
      {
        dtype: TEXT_MODEL_DTYPE,
      },);

    console.log("CLIP text model loaded");
  })().catch((error) => {
    textInitPromise = null;
    throw error;
  });

  return textInitPromise;
}

/** Initialize the CLIP image components only when an image is indexed. */
async function initVisionModel() {
  if (processor && visionModel) {
    return;
  }

  if (visionInitPromise) {
    return visionInitPromise;
  }

  visionInitPromise = (async () => {
    console.log("Loading CLIP image model...");

    // Convert a raw image into the pixel input expected by CLIP.
    processor =
      await AutoProcessor.from_pretrained(
        IMAGE_MODEL_ID,
      );

    // The projection layer maps image features into the same vector space.
    visionModel =
      await CLIPVisionModelWithProjection
        .from_pretrained(IMAGE_MODEL_ID);

    console.log("CLIP image model loaded");
  })().catch((error) => {
    visionInitPromise = null;
    throw error;
  });

  return visionInitPromise;
}

/**
 * L2-normalize a vector.
 *
 * After normalization, the vector length is 1, so the dot product can be
 * used as cosine similarity when comparing embeddings.
 */
function normalize(
  vector: number[],
): number[] {
  // Calculate sqrt(x1^2 + x2^2 + ... + xn^2).
  const norm = Math.sqrt(
    vector.reduce(
      (sum, x) => sum + x * x,
      0,
    ),
  );

  // Avoid division by zero for a zero vector.
  if (norm === 0) {
    return vector;
  }

  // Divide each component by the vector norm.
  return vector.map(
    x => x / norm,
  );
}

/**
 * Generate an embedding for a local image.
 *
 * @param imagePath Path to the local image file.
 * @returns A normalized image embedding.
 */
export async function embedImage(
  imagePath: string,
): Promise<number[]> {
  // Ensure the shared CLIP model has been initialized.
  await initVisionModel();

  // Read the image from the local filesystem.
  const image =
    await RawImage.read(
      imagePath,
    );

  // Apply CLIP-specific image preprocessing.
  const imageInputs =
    await processor(image);

  // Run vision inference and read the projected image embedding.
  const output =
    await visionModel(
      imageInputs,
    );

  // Convert the returned TypedArray into a regular number array.
  const vector = Array.from(
    output.image_embeds.data,
  ) as number[];

  // Return a normalized vector for cosine-similarity search.
  return normalize(vector);
}

/**
 * Generate an embedding for a text query or image description.
 *
 * @param text Text to encode.
 * @returns A normalized text embedding.
 */
export async function embedText(
  text: string,
): Promise<number[]> {
  const vectors = await embedTexts([text]);
  return vectors[0];
}

/** Generate normalized embeddings for a batch of texts. */
export async function embedTexts(
  texts: string[],
): Promise<number[][]> {
  if (texts.length === 0) {
    return [];
  }

  await initTextModel();

  // Tokenize the text and pad/truncate it to the model's input format.
  const inputs =
    await tokenizer(
      texts,
      {
        padding: true,
        truncation: true,
      },
    );

  // Run text inference and read the projected text embedding.
  const output =
    await textModel(inputs);

  const data = Array.from(
    output.sentence_embedding.data,
  ) as number[];

  const dimensions =
    output.sentence_embedding.dims?.at(-1) ??
    data.length / texts.length;

  const vectors: number[][] = [];

  for (let index = 0; index < texts.length; index += 1) {
    const start = index * dimensions;
    const vector = data.slice(
      start,
      start + dimensions,
    );

    vectors.push(normalize(vector));
  }

  return vectors;
}
