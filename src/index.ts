/*
export function main(): void {
  console.log("image-search is ready");
}

if (require.main === module) {
  main();
}
 */
import fs from "node:fs/promises";
import path from "node:path";

import {
  addImage,
  deletedAllImage,
  deleteImage,
  search,
} from "./image-service.js";

const IMAGE_EXTENSIONS = new Set([
  ".jpg",
  ".jpeg",
  ".png",
  ".webp",
  ".gif",
  ".bmp",
  ".tiff",
]);

async function getImages(dir: string): Promise<string[]> {
  const entries = await fs.readdir(dir, {
    withFileTypes: true,
  });

  return entries
    .filter((entry) => entry.isFile())
    .filter((entry) =>
      IMAGE_EXTENSIONS.has(
        path.extname(entry.name).toLowerCase(),
      ),
    )
    .map((entry) =>
      path.join(dir, entry.name),
    );
}
async function main() {
  const [command, ...arguments_] = process.argv.slice(2);

  if (!command) {
    console.log(
      "Usage: npm run dev -- search <query> | add <image> [name] [category] | delete <id> | delete-all",
    );
    return;
  }

  if (command === "search") {
    console.dir(
      await search(arguments_.join(" ")),
      { depth: null },
    );
    return;
  }

  if (command === "add") {
    const [sourcePath, name, category] = arguments_;

    if (!sourcePath) {
      throw new Error("add requires an image path");
    }

    console.log(
      await addImage(sourcePath, name, { category }),
    );
    return;
  }

  if (command === "delete") {
    const id = Number(arguments_[0]);

    if (!Number.isInteger(id)) {
      throw new Error("delete requires an integer image id");
    }

    console.log(deleteImage(id));
    return;
  }

  if (command === "delete-all") {
    console.log(deletedAllImage());
    return;
  }

  // A bare command is treated as a query for quick manual testing.
  console.dir(
    await search([command, ...arguments_].join(" ")),
    { depth: null },
  );
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
