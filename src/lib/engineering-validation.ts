import { createHash } from 'node:crypto';
import { createReadStream, promises as fs } from 'node:fs';
import type { AnalysisSnapshot, CocoGtJson } from './det-analysis';
import { baselineParams, evaluate, prepareClass } from './det-tuning';
import { isInside } from './safe-path';

type Frame = { image: number; sha256: string; hits: Array<{ category: number; box: number[]; score: number }> };

function reviewFrames(input: unknown, limit: number) {
  const frames: Frame[] = [];
  if (!Array.isArray(input)) return frames;
  for (const f of input) {
    if (!f || count(f.image) === null || !/^[a-f0-9]{64}$/.test(text(f.sha256) || '') ||
        !Array.isArray(f.hits) || !f.hits.every((h: Frame['hits'][number]) =>
          count(h?.category) !== null && ratio(h.score) !== null && Array.isArray(h.box) &&
          h.box.length === 4 && h.box.every(Number.isFinite) && h.box[2] > 0 && h.box[3] > 0)) continue;
    const frame: Frame = { image: f.image, sha256: f.sha256,
      hits: f.hits.map(({ category, box, score }: Frame['hits'][number]) => ({ category, box, score })) };
    const size = Buffer.byteLength(JSON.stringify(frame)) + 1;
    if (size > limit) continue;
    limit -= size;
    frames.push(frame);
  }
  return frames;
}

// This is the fixed operating point, not a user-selected tuning report.
export async function analysisEvidence(snapshot: AnalysisSnapshot, gt: CocoGtJson, annotation: string) {
  if (!snapshot.imageDir || !snapshot.effective.nms?.tunable || !snapshot.categories.length) return null;
  const root = await fs.realpath(snapshot.imageDir);
  const hash = createHash('sha256').update(JSON.stringify(gt));
  const frames = new Map<number, Frame>();
  for (const image of snapshot.images) {
    const file = await fs.realpath(image.file);
    if (!isInside(root, file) || !(await fs.stat(file)).isFile()) return null;
    const bytes = createHash('sha256');
    for await (const chunk of createReadStream(file)) bytes.update(chunk);
    const digest = bytes.digest();
    hash.update(digest);
    frames.set(image.id, { image: image.id, sha256: digest.toString('hex'), hits: [] });
  }
  const score = Math.max(0.5, snapshot.effective.nms.scoreThreshold ?? 0);
  const params = baselineParams(snapshot, score);
  const prepared = new Map(snapshot.categories.map(c => [c.id, prepareClass(snapshot, c.id, params[c.id], 0.5)]));
  const result = evaluate(snapshot, params, { prepared, matchIou: 0.5 });
  const errors: Array<{ image: number; category: number; kind: string; box: number[];
    instance: number | null; score: number | null }> = [];
  const indexes = new Map(snapshot.categories.map((c, i) => [c.id, i]));
  for (const [id, group] of prepared) {
    for (const d of group.dets) {
      if (d.status === 'tp' && d.score >= score) frames.get(d.imageId)?.hits.push({
        category: indexes.get(id)!, box: [d.x,d.y,d.w,d.h], score: d.score,
      });
    }
    for (const g of group.gts) {
      if (errors.length >= 2000) break;
      if (g.matchScore === null || g.matchScore < score) errors.push({
        image: g.imageId, category: indexes.get(id)!, kind: 'fn', box: [g.x, g.y, g.w, g.h],
        instance: g.index, score: null,
      });
    }
  }
  for (const d of result.fpDets) {
    if (errors.length >= 2000) break;
    errors.push({ image: d.imageId, category: indexes.get(d.catId)!, kind: 'fp',
      box: [d.x, d.y, d.w, d.h], instance: null, score: d.score });
  }
  const priority = new Set(errors.map(e => e.image));
  return {
    frames: reviewFrames([...frames.values()].sort((a,b) => Number(priority.has(b.image))-Number(priority.has(a.image))), 768*1024),
    annotationSha256: createHash('sha256').update(annotation).digest('hex'),
    errors, errorsTruncated: errors.length !== result.instances.fn + result.instances.fp,
    samples: snapshot.images.length, datasetSha256: hash.digest('hex'),
    protocol: `paddle-v1/iou50/score${score}/${JSON.stringify(snapshot.effective.nms)}`,
    classes: result.perClass.map(({ name, tp, fn, fp }) => ({ name, tp, fn, fp })),
  };
}

type Validation = {
  id: string; name: string; updatedAt: Date; type: string; projectId: string;
  trainingJobId: string | null; status: string; resultJson: string | null;
};

const ratio = (v: unknown) => typeof v === 'number' && v >= 0 && v <= 1 ? v : null;
const count = (v: unknown) => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : null;
const positive = (v: unknown) => typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null;
const text = (v: unknown) => typeof v === 'string' && v.length <= 512 ? v : null;

export function validationSummary({ resultJson, ...job }: Validation) {
  let raw;
  try { raw = JSON.parse(resultJson || '{}'); } catch { raw = {}; }
  const metrics = raw?.coco ?? raw;
  const proof = raw?.engineering;
  const rows = Array.isArray(proof?.classes) ? proof.classes : [];
  const classes = rows.slice(0, 512).map((r: Record<string, unknown>) => ({
    name: text(r?.name), tp: count(r?.tp), fp: count(r?.fp), fn: count(r?.fn), ap50: ratio(r?.ap50),
  }));
  if (!rows.length && Array.isArray(raw?.classIoU)) {
    raw.classIoU.slice(0, 512).forEach((value: unknown, index: number) =>
      classes.push({ name: String(index), iou: ratio(value) }));
  }
  const dataset = text(proof?.datasetSha256);
  const errors = Array.isArray(proof?.errors) ? proof.errors : null;
  const valid = errors && errors.length <= 2000 && errors.every((e: Record<string, unknown>) =>
    count(e?.image) !== null && count(e.category) !== null && Array.isArray(e.box) && e.box.length === 4 &&
    e.box.every(Number.isFinite) && e.box[2] > 0 && e.box[3] > 0 &&
    ((e.kind === 'fn' && count(e.instance) !== null) || (e.kind === 'fp' && ratio(e.score) !== null)));
  return {
    ...job, samples: count(proof?.samples ?? raw?.imageCount ?? raw?.samplesCount),
    frames: reviewFrames(proof?.frames, 768*1024),
    errors: valid ? errors.map(({ image, category, kind, box, instance, score }: Record<string, unknown>) =>
      ({ image, category, kind, box, instance: count(instance), score: ratio(score) })) : null,
    errorsTruncated: Boolean(proof?.errorsTruncated || (errors && !valid)),
    annotationSha256: /^[\da-f]{64}$/.test(text(proof?.annotationSha256) || '') ? proof.annotationSha256 : null,
    datasetSha256: dataset && /^[\da-f]{64}$/.test(dataset) ? dataset : null,
    protocol: text(proof?.protocol), benchmark: text(proof?.benchmark),
    classes, truncated: rows.length > 512 || (raw?.classIoU?.length ?? 0) > 512,
    modelSha256: /^[\da-f]{64}$/.test(text(proof?.modelSha256) || '') ? proof.modelSha256 : null,
    map: ratio(proof?.map ?? metrics?.mAP), map50: ratio(proof?.map50 ?? metrics?.mAP50), map75: ratio(metrics?.mAP75),
    maskMap: ratio(metrics?.mAP_segm), miou: ratio(metrics?.mIoU), dice: ratio(metrics?.dice),
    accuracy: ratio(metrics?.acc), imageAuroc: ratio(metrics?.imageAuroc), imageF1: ratio(metrics?.imageF1),
    pixelAuroc: ratio(metrics?.pixelAuroc), pixelF1: ratio(metrics?.pixelF1),
    latencyMs: positive(proof?.latencyMs), p95Ms: positive(proof?.p95Ms),
    gpuMiB: positive(proof?.gpuMiB), rssMiB: positive(proof?.rssMiB), modelBytes: count(proof?.modelBytes),
  };
}
