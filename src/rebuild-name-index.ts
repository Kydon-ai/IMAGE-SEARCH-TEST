import { db } from "./db.js";
import { embedTexts } from "./embedding.js";

const BATCH_SIZE = 32;

async function main() {
  const rows = db.prepare(`
    SELECT id, name
    FROM images
    ORDER BY id
  `).all() as Array<{
    id: number;
    name: string;
  }>;

  const update = db.prepare(`
    UPDATE images
    SET name_embedding = ?
    WHERE id = ?
  `);

  for (
    let offset = 0;
    offset < rows.length;
    offset += BATCH_SIZE
  ) {
    const batch = rows.slice(
      offset,
      offset + BATCH_SIZE,
    );
    const vectors = await embedTexts(
      batch.map((row) => row.name),
    );

    const writeBatch = db.transaction(() => {
      batch.forEach((row, index) => {
        update.run(
          Buffer.from(
            new Float32Array(vectors[index]).buffer,
          ),
          row.id,
        );
      });
    });

    writeBatch();

    console.log(
      `Indexed name embeddings: ${Math.min(
        offset + batch.length,
        rows.length,
      )}/${rows.length}`,
    );
  }

  console.log("Name embedding index is ready");
  db.close();
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});

