import * as fs from "fs";
import * as path from "path";

import { frameworkMeta } from "./frameworks";
import { resolveJobDir } from "./job-console";

/**
 * Resume-from-checkpoint support (server-only: reads the filesystem).
 *
 * `listResumeCheckpoints` inventories the checkpoints a failed/stopped job can
 * actually resume from — which is a *stricter* set than "checkpoint files that
 * exist": resuming also needs the optimizer state, or the trainer silently
 * restarts at step 0 (ppdet does exactly that without a `.pdopt` sibling).
 *
 * What each framework's `meta.resume.target` expects is declared once in
 * `FRAMEWORK_META`; this module produces the matching `path`, and
 * `buildResumeCommand` in `job-commands.ts` turns it into CLI text.
 */

export interface ResumeCheckpoint {
  /** Display/lookup name, e.g. "9", "best_model", "iter_2000". */
  name: string;
  /** Numeric step parsed from the name, or null for non-numeric names. */
  step: number | null;
  /** What the resume flag expects (per `meta.resume.target`). */
  path: string;
  mtime: string;
}

/**
 * Absolute save directory for a job (`outputDir`, resolved the same way the
 * console-log path is). `null` when the job has no output dir.
 */
export function resolveJobSaveDir(
  outputDir: string | null | undefined,
  workDir: string | null | undefined,
): string | null {
  return resolveJobDir(outputDir, workDir);
}

function stat(pathname: string): fs.Stats | null {
  try {
    return fs.statSync(pathname);
  } catch {
    return null;
  }
}

/**
 * Checkpoints in `saveDir` the framework can resume from, newest first:
 * numeric-step checkpoints sorted by step descending, then non-numeric ones
 * (e.g. `best_model`) by mtime descending — so index 0 is the latest snapshot.
 *
 * Returns [] for unsupported frameworks and missing/unreadable directories.
 */
export function listResumeCheckpoints(
  framework: string | null | undefined,
  saveDir: string,
): ResumeCheckpoint[] {
  const meta = frameworkMeta(framework);
  if (!meta.resume || !saveDir) return [];
  const dirStat = stat(saveDir);
  if (!dirStat?.isDirectory()) return [];

  const out: ResumeCheckpoint[] = [];

  if (meta.resume.target === "prefix") {
    // Flat layout (PaddleDetection): <save_dir>/<name>.pdparams, resumable only
    // with the <name>.pdopt optimizer state beside it. `model_final` is excluded
    // — training already ran to completion when it exists.
    let files: string[];
    try {
      files = fs.readdirSync(saveDir);
    } catch {
      return [];
    }
    for (const file of files) {
      if (!file.endsWith(".pdparams")) continue;
      const name = file.slice(0, -".pdparams".length);
      if (name === "model_final") continue;
      const prefix = path.join(saveDir, name);
      if (!stat(`${prefix}.pdopt`)?.isFile()) continue;
      const st = stat(`${prefix}.pdparams`);
      if (!st?.isFile()) continue;
      out.push({
        name,
        step: /^\d+$/.test(name) ? parseInt(name, 10) : null,
        path: prefix,
        mtime: st.mtime.toISOString(),
      });
    }
  } else {
    // Nested layout: <save_dir>/<dirName>/<weightFile>. 'dir' targets the
    // folder itself (PaddleSeg parses N from `iter_N`), 'file' targets the
    // weight file (torchtrain). The dir name pattern depends on the step unit.
    const dirRe =
      meta.stepUnit === "iter" ? /^iter_(\d+)$/ : /^epoch_(\d+)$/;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(saveDir, { withFileTypes: true });
    } catch {
      return [];
    }
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const m = dirRe.exec(entry.name);
      if (!m) continue;
      const dirPath = path.join(saveDir, entry.name);
      const weightsPath = path.join(dirPath, meta.weightFile);
      if (!stat(weightsPath)?.isFile()) continue;
      if (framework === "PaddleSeg") {
        // Same rule as the flat layout: no optimizer state, no resume.
        if (!stat(path.join(dirPath, "model.pdopt"))?.isFile()) continue;
      }
      const st = stat(meta.resume.target === "dir" ? dirPath : weightsPath);
      if (!st) continue;
      out.push({
        name: entry.name,
        step: parseInt(m[1], 10),
        path: meta.resume.target === "dir" ? dirPath : weightsPath,
        mtime: st.mtime.toISOString(),
      });
    }
  }

  out.sort((a, b) => {
    if (a.step !== null && b.step !== null) return b.step - a.step;
    if (a.step !== null) return -1;
    if (b.step !== null) return 1;
    return b.mtime.localeCompare(a.mtime);
  });
  return out;
}
