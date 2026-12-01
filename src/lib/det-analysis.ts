/**
 * PaddleDetection per-class threshold analysis — config extraction and the
 * on-disk snapshot format.
 *
 * An `analysis` validation job runs `tools/eval.py --output_eval <dir>`, which
 * makes the COCO metric drop `<dir>/bbox.json` next to the console metrics.
 * This module turns that file plus the eval COCO annotation json into a
 * compact `analysis.json` snapshot; `det-tuning.ts` then does all threshold
 * statistics purely in memory.
 *
 * Deliberately filesystem-free: callers read the JSON files and hand in the
 * parsed content, so the module stays importable from browser code (the
 * threshold tuning page uses the snapshot types and resolvers directly).
 */

import { parseDocument, isMap, isScalar } from 'yaml';
import { joinPath } from './job-commands';

/** NMS block found inside the model config (e.g. `PPYOLOEHead.nms`). */
export interface EffectiveNms {
  /** Dotted path the block was found at, e.g. `PPYOLOEHead.nms`. */
  path: string;
  name: string;
  scoreThreshold: number | null;
  nmsThreshold: number | null;
  keepTopK: number | null;
  nmsTopK: number | null;
  /**
   * Only `MultiClassNMS` is per-class greedy NMS, which commutes with score
   * thresholding — the invariant the tuning engine's fast path relies on.
   * Other NMS variants are reported but marked non-tunable.
   */
  tunable: boolean;
}

export interface EffectiveEvalDataset {
  datasetDir: string | null;
  annoPath: string | null;
  imageDir: string | null;
}

/**
 * The post-processing parameters a PaddleDetection model effectively runs
 * with. Paddle has no per-class thresholds: the score floor is the NMS
 * `score_threshold` (detections below it never reach `bbox.json`), the
 * deployment threshold is `draw_threshold` (default 0.5 in
 * `tools/infer.py` / `infer_cfg.yml`), and there is no area filter.
 */
export interface PaddleDetEffectiveParams {
  metric: string | null;
  numClasses: number | null;
  architecture: string | null;
  evalSize: number[] | null;
  nms: EffectiveNms | null;
  /** Deployment-side `draw_threshold`; not part of the YAML, defaults to 0.5. */
  drawThreshold: number;
  evalDataset: EffectiveEvalDataset | null;
}

const DEFAULT_DRAW_THRESHOLD = 0.5;

/** Read a finite number from an unknown YAML value, else null. */
function num(v: unknown): number | null {
  const n = typeof v === 'string' ? Number(v) : v;
  return typeof n === 'number' && Number.isFinite(n) ? n : null;
}

function str(v: unknown): string | null {
  return typeof v === 'string' && v.length > 0 ? v : null;
}

/** Depth-first scan for a `nms` key whose value is a map with a `name`. */
function findNms(node: unknown, path: string[]): EffectiveNms | null {
  if (!node || typeof node !== 'object' || Array.isArray(node)) return null;
  for (const [key, value] of Object.entries(node as Record<string, unknown>)) {
    if (
      key === 'nms' &&
      value && typeof value === 'object' && !Array.isArray(value) &&
      typeof (value as Record<string, unknown>).name === 'string'
    ) {
      const nms = value as Record<string, unknown>;
      const name = nms.name as string;
      return {
        path: [...path, 'nms'].join('.'),
        name,
        scoreThreshold: num(nms.score_threshold),
        nmsThreshold: num(nms.nms_threshold),
        keepTopK: num(nms.keep_top_k),
        nmsTopK: num(nms.nms_top_k),
        tunable: name === 'MultiClassNMS',
      };
    }
  }
  for (const [key, value] of Object.entries(node as Record<string, unknown>)) {
    const found = findNms(value, [...path, key]);
    if (found) return found;
  }
  return null;
}

/**
 * Extract the effective post-processing params from a merged PaddleDetection
 * job config. Uses `parseDocument` + `toJS` — custom tags (`!COCODataSet`)
 * are irrelevant for reading values, and `toJS` resolves the anchors job
 * configs use for `eval_size` (`&eval_size [*h, *w]`).
 */
export function extractPaddleDetEffectiveParams(yamlText: string | null | undefined): PaddleDetEffectiveParams {
  const empty: PaddleDetEffectiveParams = {
    metric: null, numClasses: null, architecture: null, evalSize: null,
    nms: null, drawThreshold: DEFAULT_DRAW_THRESHOLD, evalDataset: null,
  };
  if (!yamlText || !yamlText.trim()) return empty;
  try {
    const doc = parseDocument(yamlText, { logLevel: 'silent' });
    if (doc.errors.length > 0 || !isMap(doc.contents)) return empty;
    const js = doc.toJS() as Record<string, unknown>;

    const evalDs = js.EvalDataset && typeof js.EvalDataset === 'object'
      ? (js.EvalDataset as Record<string, unknown>) : null;

    let evalSize: number[] | null = null;
    if (Array.isArray(js.eval_size)) {
      evalSize = js.eval_size.map(num).filter((n): n is number => n !== null);
      if (evalSize.length === 0) evalSize = null;
    }

    return {
      metric: str(js.metric),
      numClasses: num(js.num_classes),
      architecture: str(js.architecture),
      evalSize,
      nms: findNms(js, []),
      drawThreshold: DEFAULT_DRAW_THRESHOLD,
      evalDataset: evalDs ? {
        datasetDir: str(evalDs.dataset_dir),
        annoPath: str(evalDs.anno_path),
        imageDir: str(evalDs.image_dir),
      } : null,
    };
  } catch {
    return empty;
  }
}

/** True when `p` is a Windows/UNC-absolute path (drive letter or `\\`). */
export function isAbsolutePath(p: string): boolean {
  return /^[A-Za-z]:[\\/]/.test(p) || p.startsWith('\\\\') || p.startsWith('/');
}

/** Join `child` onto `base` unless `child` is already absolute. */
export function resolvePath(base: string | null | undefined, child: string | null | undefined): string | null {
  if (!child) return null;
  if (isAbsolutePath(child)) return child.replace(/\\/g, '/');
  if (!base) return child.replace(/\\/g, '/');
  return joinPath(base, child);
}

// ---------------------------------------------------------------------------
// Snapshot
// ---------------------------------------------------------------------------

export interface SnapshotCategory { id: number; name: string }
export interface SnapshotImage { id: number; file: string; w: number; h: number }

/** GT record: [imageId, catId, x, y, w, h, iscrowd] */
export type SnapshotGt = [number, number, number, number, number, number, number];
/** Det record: [imageId, catId, x, y, w, h, score] */
export type SnapshotDet = [number, number, number, number, number, number, number];

export interface AnalysisSnapshot {
  version: 1;
  createdAt: string;
  configPath: string | null;
  weightsPath: string | null;
  annoPath: string | null;
  imageDir: string | null;
  effective: PaddleDetEffectiveParams;
  categories: SnapshotCategory[];
  images: SnapshotImage[];
  gts: SnapshotGt[];
  dets: SnapshotDet[];
}

interface CocoImage { id: number; file_name?: string; width?: number; height?: number }
interface CocoAnnotation {
  id?: number; image_id: number; category_id: number;
  bbox?: [number, number, number, number]; iscrowd?: number;
}
interface CocoCategory { id: number; name?: string }
export interface CocoGtJson {
  images?: CocoImage[];
  annotations?: CocoAnnotation[];
  categories?: CocoCategory[];
}
interface CocoDetResult {
  image_id: number; category_id: number;
  bbox?: [number, number, number, number]; score?: number;
}

export interface AnalysisMeta {
  configPath?: string | null;
  weightsPath?: string | null;
  annoPath?: string | null;
  imageDir?: string | null;
}

const r2 = (n: number) => Math.round(n * 100) / 100;
const r4 = (n: number) => Math.round(n * 10000) / 10000;

/**
 * Build the compact snapshot written to `<output_eval>/analysis.json`.
 *
 * `imageRoot` is the already-resolved directory `image_id.file_name` paths are
 * relative to (the caller resolves the dataset's dataset_dir/image_dir against
 * the Paddle repo cwd). Detection rows whose `image_id` is not in the GT image
 * list are dropped — the eval was run against exactly these images, so a
 * stray id means the two files do not belong together.
 */
export function buildAnalysisSnapshot(args: {
  gtJson: CocoGtJson;
  bboxJson: CocoDetResult[] | null | undefined;
  imageRoot: string;
  effective: PaddleDetEffectiveParams;
  meta?: AnalysisMeta;
}): AnalysisSnapshot {
  const { gtJson, bboxJson, imageRoot, effective, meta } = args;

  const images: SnapshotImage[] = (gtJson.images ?? []).map((im) => {
    const fileName = im.file_name ?? '';
    return {
      id: im.id,
      file: isAbsolutePath(fileName) ? fileName.replace(/\\/g, '/') : joinPath(imageRoot, fileName),
      w: im.width ?? 0,
      h: im.height ?? 0,
    };
  });
  const imageIds = new Set(images.map((im) => im.id));

  const gts: SnapshotGt[] = (gtJson.annotations ?? [])
    .filter((a) => imageIds.has(a.image_id) && Array.isArray(a.bbox))
    .map((a) => [
      a.image_id, a.category_id,
      r2(a.bbox![0]), r2(a.bbox![1]), r2(a.bbox![2]), r2(a.bbox![3]),
      a.iscrowd ? 1 : 0,
    ]);

  const dets: SnapshotDet[] = (bboxJson ?? [])
    .filter((d) => imageIds.has(d.image_id) && Array.isArray(d.bbox))
    .map((d) => [
      d.image_id, d.category_id,
      r2(d.bbox![0]), r2(d.bbox![1]), r2(d.bbox![2]), r2(d.bbox![3]),
      r4(typeof d.score === 'number' && Number.isFinite(d.score) ? d.score : 0),
    ]);

  return {
    version: 1,
    createdAt: new Date().toISOString(),
    configPath: meta?.configPath ?? null,
    weightsPath: meta?.weightsPath ?? null,
    annoPath: meta?.annoPath ?? null,
    imageDir: imageRoot ?? meta?.imageDir ?? null,
    effective,
    categories: (gtJson.categories ?? [])
      .filter((c) => typeof c.id === 'number')
      .map((c) => ({ id: c.id, name: c.name ?? `class_${c.id}` })),
    images,
    gts,
    dets,
  };
}

/**
 * Category names in declared order, used to check that an override annotation
 * file lines up with the training eval dataset — a different category order
 * would silently misalign `category_id` against `num_classes`.
 */
export function categorySignature(json: CocoGtJson | null | undefined): { id: number; name: string }[] {
  return (json?.categories ?? [])
    .filter((c) => typeof c.id === 'number')
    .map((c) => ({ id: c.id, name: c.name ?? '' }));
}

export function categoriesMatch(a: { id: number; name: string }[], b: { id: number; name: string }[]): boolean {
  if (a.length !== b.length) return false;
  return a.every((c, i) => c.id === b[i].id && c.name === b[i].name);
}

export { isScalar };
