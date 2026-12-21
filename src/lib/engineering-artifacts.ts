import { createHash } from 'node:crypto';
import { createReadStream, promises as fs } from 'node:fs';
import * as path from 'node:path';
import { isInside } from './safe-path';

const extensions = new Set(['.onnx', '.pdmodel', '.pdiparams', '.json', '.pt', '.torchscript', '.data', '.bin']);

// Only the owner's standard export tree. Never follow paths from registry entries.
export async function fingerprints(base: string, owner: string, name: string, budget: { bytes: number }) {
  const files: { name: string; sha256: string; bytes: number }[] = [];
  if (!base || !path.isAbsolute(base) || !owner || !name ||
      [owner, name].some(s => /[\\/:]/.test(s) || /^\.+$/.test(s))) return { files, status: 'unavailable' };
  try {
    let root = await fs.realpath(base);
    for (const part of [owner, 'jobs', name, 'export_model']) {
      const next = path.join(root, part);
      if ((await fs.lstat(next)).isSymbolicLink()) throw new Error();
      const real = await fs.realpath(next);
      if (!isInside(root, real) || real === root) throw new Error();
      root = real;
    }
    let remaining = 512;
    async function walk(dir: string, depth: number) {
      for (const entry of await fs.readdir(dir, { withFileTypes: true })) {
        if (--remaining < 0 || entry.isSymbolicLink()) throw new Error();
        const file = await fs.realpath(path.join(dir, entry.name));
        if (!isInside(root, file)) throw new Error();
        if (entry.isDirectory()) {
          if (!depth) throw new Error();
          await walk(file, depth - 1);
        } else if (entry.isFile() && extensions.has(path.extname(file).toLowerCase())) {
          const stat = await fs.stat(file);
          if (!stat.size || files.length >= 64 || stat.size > budget.bytes) throw new Error();
          budget.bytes -= stat.size;
          const hash = createHash('sha256');
          for await (const chunk of createReadStream(file, { end: stat.size - 1 })) hash.update(chunk);
          const end = await fs.stat(file);
          if (end.size !== stat.size || end.mtimeMs !== stat.mtimeMs) throw new Error();
          files.push({ name: path.relative(root, file).split(path.sep).join('/'), sha256: hash.digest('hex'), bytes: stat.size });
        }
      }
    }
    await walk(root, 3);
    return { files, status: files.length ? 'indexed' : 'empty' };
  } catch {
    return { files: [], status: 'unavailable' };
  }
}
