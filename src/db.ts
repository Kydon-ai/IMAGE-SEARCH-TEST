import Database from "better-sqlite3";
import fs from "node:fs";

fs.mkdirSync("./data", {
  recursive: true,
});

export const db = new Database(
  "./data/app.db",
);

db.exec(`
  CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    original_filename TEXT NOT NULL DEFAULT '',

    name TEXT NOT NULL,

    category TEXT NOT NULL DEFAULT 'unknown',

    image_path TEXT NOT NULL,

    embedding BLOB NOT NULL,

    image_embedding BLOB,

    name_embedding BLOB,

    created_at TEXT NOT NULL
      DEFAULT CURRENT_TIMESTAMP
  );
`);

// Keep the database compatible with the original four-column schema.
const columns = new Set(
  (db.prepare("PRAGMA table_info(images)").all() as Array<{
    name: string;
  }>).map((column) => column.name),
);

if (!columns.has("original_filename")) {
  db.exec(`
    ALTER TABLE images
    ADD COLUMN original_filename TEXT NOT NULL DEFAULT ''
  `);
}

if (!columns.has("category")) {
  db.exec(`
    ALTER TABLE images
    ADD COLUMN category TEXT NOT NULL DEFAULT 'unknown'
  `);
}

if (!columns.has("image_embedding")) {
  db.exec(`
    ALTER TABLE images
    ADD COLUMN image_embedding BLOB
  `);
}

if (!columns.has("name_embedding")) {
  db.exec(`
    ALTER TABLE images
    ADD COLUMN name_embedding BLOB
  `);
}

// Existing records stored the image vector in `embedding`. Copy it into the
// explicit column and use the old name as the best available filename.
db.exec(`
  UPDATE images
  SET image_embedding = embedding
  WHERE image_embedding IS NULL
`);

db.exec(`
  UPDATE images
  SET original_filename = name
  WHERE original_filename = ''
`);

db.exec(`
  UPDATE images
  SET category = lower(substr(name, 1, instr(name, '-') - 1))
  WHERE category = 'unknown'
    AND instr(name, '-') > 1
`);
