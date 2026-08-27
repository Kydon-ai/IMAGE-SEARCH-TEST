import { readdir } from "node:fs/promises";
import path from "node:path";

const IMAGE_EXTENSIONS = new Set([
  ".avif",
  ".bmp",
  ".gif",
  ".heic",
  ".heif",
  ".jpeg",
  ".jpg",
  ".png",
  ".tif",
  ".tiff",
  ".webp",
]);

/**
 * 递归获取目录下的所有图片文件。
 * 调用示例：npx tsx .\src\utils\image-files.ts 图像目录
 * 返回绝对路径，并按路径排序以保证结果稳定。
 */
export async function listImageFiles(directory: string): Promise<string[]> {
  const rootDirectory = path.resolve(directory);
  const imageFiles: string[] = [];

  /** 递归遍历当前目录及其所有子目录。 */
  async function visit(currentDirectory: string): Promise<void> {
    const entries = await readdir(currentDirectory, { withFileTypes: true });

    for (const entry of entries) {
      const absolutePath = path.join(currentDirectory, entry.name);

      if (entry.isDirectory()) {
        await visit(absolutePath);
        continue;
      }

      if (
        entry.isFile() &&
        IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
      ) {
        imageFiles.push(path.resolve(absolutePath));
      }
    }
  }

  await visit(rootDirectory);
  return imageFiles.sort((left, right) => left.localeCompare(right));
}

/** 处理命令行参数并输出图片绝对路径列表。 */
async function runCli(): Promise<void> {
  const directory = process.argv[2];

  if (!directory) {
    console.error("Usage: npx tsx src/utils/image-files.ts <directory>");
    process.exitCode = 1;
    return;
  }

  const imageFiles = await listImageFiles(directory);
  let str = "\"" +  imageFiles.join("\",\n\"") + "\""
  process.stdout.write(str);

  if (imageFiles.length > 0) {
    process.stdout.write("\n");
  }
}

if (require.main === module) {
  runCli().catch((error: unknown) => {
    console.error(error);
    process.exitCode = 1;
  });
}
