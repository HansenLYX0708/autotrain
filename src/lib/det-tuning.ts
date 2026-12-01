/**
 * Per-class post-processing tuning engine for PaddleDetection analysis
 * snapshots (`det-analysis.ts`).
 *
 * The key property that makes this fast: MultiClassNMS is per-class greedy
 * NMS, and both greedy NMS and greedy score-ordered GT matching commute with
 * score thresholding. So `prepareClass` filters by area/side, optionally
 * applies a stricter local NMS, and matches every surviving detection once —
 * recording on each matched GT the score of the detection that claimed it.
 * Evaluating any score threshold afterwards is an O(n) scan; no re-matching.
 *
 * Everything is pure — no `fs` — so the tuning page runs it in `useMemo`.
 */

import type { AnalysisSnapshot } from './det-analysis';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ClassParams {
  /** Score threshold; the model's NMS `score_threshold` is the lower bound. */
  scoreThreshold: number;
  /** Minimum box area in px^2 (w*h). 0 disables. */
  minArea: number;
  /** Minimum of min(w,h) in px. 0 disables. */
  minSide: number;
  /**
   * NMS IoU. `null` or a value >= the model's `nms_threshold` means
   * "unchanged"; a stricter value applies an extra local greedy NMS per image
   * per class. Inputs above the model value are clamped to it. Ignored when
   * the model's NMS is not `MultiClassNMS` (`effective.nms.tunable`).
   */
  nmsIou: number | null;
}

export interface TuningOptions {
  /** IoU a detection needs against a GT to claim it. Default 0.5. */
  matchIou?: number;
}

export type DetStatus = 'tp' | 'fp' | 'ignored';

export interface PreparedDet {
  imageId: number;
  x: number; y: number; w: number; h: number;
  score: number;
  status: DetStatus;
  /** Index into `PreparedClass.gts` for matched detections. */
  gtIndex: number | null;
}

export interface PreparedGt {
  /** Index of this record in `PreparedClass.gts` (stable id for drill-down). */
  index: number;
  imageId: number;
  x: number; y: number; w: number; h: number;
  /** Score of the detection that matched this GT, or null when unmatched. */
  matchScore: number | null;
}

/** Per-class match state independent of the score threshold. */
export interface PreparedClass {
  catId: number;
  dets: PreparedDet[];
  /**
   * Non-crowd GTs of this class, in snapshot order. Crowd GTs are never
   * counted as instances — they only serve as "ignore" regions during
   * matching inside `prepareClass` and are not retained here.
   */
  gts: PreparedGt[];
  /** Images containing at least one non-crowd GT of this class. */
  gtImageIds: Set<number>;
  /** Per image: max det score of this class (any status). */
  maxDetScoreByImage: Map<number, number>;
  /** Per image: max FP det score of this class. */
  maxFpScoreByImage: Map<number, number>;
}

export interface ClassEval {
  catId: number;
  name: string;
  gtInstances: number;
  tp: number;
  fn: number;
  fp: number;
  recall: number | null;
  precision: number | null;
  gtImages: number;
  imgUnderkill: number;
  imgUnderkillEscaped: number;
  imgOverkillOk: number;
  imgMisclass: number;
  underkillRate: number | null;
  overkillRate: number | null;
}

export interface ImageEval {
  total: number;
  ngImages: number;
  okImages: number;
  underkill: number;
  overkill: number;
  underkillRate: number | null;
  overkillRate: number | null;
}

export interface UnderkillImage { imageId: number; missedCatIds: number[]; escaped: boolean }
export interface OverkillImage { imageId: number; catIds: number[]; maxScore: number }
export interface FnGt { imageId: number; catId: number; x: number; y: number; w: number; h: number }
export interface FpDet { imageId: number; catId: number; x: number; y: number; w: number; h: number; score: number }

export interface TuningEval {
  perClass: ClassEval[];
  image: ImageEval;
  instances: { gt: number; tp: number; fn: number; fp: number; recall: number | null; precision: number | null };
  underkillImages: UnderkillImage[];
  overkillImages: OverkillImage[];
  fnGts: FnGt[];
  fpDets: FpDet[];
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const ax2 = a[0] + a[2], ay2 = a[1] + a[3];
  const bx2 = b[0] + b[2], by2 = b[1] + b[3];
  const iw = Math.min(ax2, bx2) - Math.max(a[0], b[0]);
  const ih = Math.min(ay2, by2) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

// ---------------------------------------------------------------------------
// prepareClass — the score-independent matching pass
// ---------------------------------------------------------------------------

export function prepareClass(
  snapshot: AnalysisSnapshot,
  catId: number,
  params: { minArea?: number; minSide?: number; nmsIou?: number | null },
  matchIou = 0.5,
): PreparedClass {
  const minArea = params.minArea ?? 0;
  const minSide = params.minSide ?? 0;
  const modelNmsIou = snapshot.effective.nms?.tunable
    ? (snapshot.effective.nms.nmsThreshold ?? null)
    : null;

  const gts: PreparedGt[] = [];
  const crowdByImage = new Map<number, [number, number, number, number][]>();
  const gtImageIds = new Set<number>();
  snapshot.gts.forEach((g) => {
    if (g[1] !== catId) return;
    if (g[6] === 1) {
      const list = crowdByImage.get(g[0]) ?? [];
      list.push([g[2], g[3], g[4], g[5]]);
      crowdByImage.set(g[0], list);
      return;
    }
    gts.push({
      index: gts.length, imageId: g[0],
      x: g[2], y: g[3], w: g[4], h: g[5],
      matchScore: null,
    });
    gtImageIds.add(g[0]);
  });

  const nonCrowdByImage = new Map<number, PreparedGt[]>();
  for (const gt of gts) {
    const list = nonCrowdByImage.get(gt.imageId) ?? [];
    list.push(gt);
    nonCrowdByImage.set(gt.imageId, list);
  }

  // Collect this class's detections, applying the area/side filters.
  const detsByImage = new Map<number, PreparedDet[]>();
  for (const d of snapshot.dets) {
    if (d[1] !== catId) continue;
    const [, , x, y, w, h, score] = d;
    if (w * h < minArea) continue;
    if (Math.min(w, h) < minSide) continue;
    const list = detsByImage.get(d[0]) ?? [];
    list.push({ imageId: d[0], x, y, w, h, score, status: 'fp', gtIndex: null });
    detsByImage.set(d[0], list);
  }

  const dets: PreparedDet[] = [];
  const maxDetScoreByImage = new Map<number, number>();
  const maxFpScoreByImage = new Map<number, number>();

  // Extra local NMS only when the requested IoU is stricter than the model's
  // own nms_threshold (and the model's NMS is per-class tunable).
  const extraNmsIou =
    params.nmsIou != null && modelNmsIou != null && params.nmsIou < modelNmsIou
      ? params.nmsIou
      : null;

  for (const [imageId, imgDets] of detsByImage) {
    imgDets.sort((a, b) => b.score - a.score);

    let kept = imgDets;
    if (extraNmsIou !== null) {
      kept = [];
      for (const det of imgDets) {
        const suppressed = kept.some(
          (k) => iou([k.x, k.y, k.w, k.h], [det.x, det.y, det.w, det.h]) > extraNmsIou,
        );
        if (!suppressed) kept.push(det);
      }
    }

    // Greedy score-desc matching against this image's same-class GTs.
    const imgGts = nonCrowdByImage.get(imageId) ?? [];
    const crowdGts = crowdByImage.get(imageId) ?? [];
    const used = new Set<number>();

    for (const det of kept) {
      maxDetScoreByImage.set(imageId, Math.max(maxDetScoreByImage.get(imageId) ?? 0, det.score));

      let bestIdx = -1;
      let bestIou = matchIou;
      imgGts.forEach((gt, gi) => {
        if (used.has(gi)) return;
        const v = iou([det.x, det.y, det.w, det.h], [gt.x, gt.y, gt.w, gt.h]);
        if (v >= bestIou) { bestIou = v; bestIdx = gi; }
      });

      if (bestIdx >= 0) {
        const gt = imgGts[bestIdx];
        used.add(bestIdx);
        gt.matchScore = det.score;
        det.status = 'tp';
        det.gtIndex = gt.index;
      } else if (crowdGts.some((gt) => iou([det.x, det.y, det.w, det.h], gt) >= matchIou)) {
        det.status = 'ignored';
      } else {
        det.status = 'fp';
        maxFpScoreByImage.set(imageId, Math.max(maxFpScoreByImage.get(imageId) ?? 0, det.score));
      }
      dets.push(det);
    }
  }

  return { catId, dets, gts, gtImageIds, maxDetScoreByImage, maxFpScoreByImage };
}

// ---------------------------------------------------------------------------
// evaluate — apply score thresholds on top of the prepared match state
// ---------------------------------------------------------------------------

/** Detections that count toward "image produced a call": TP and FP. */
function isKept(status: DetStatus): boolean {
  return status === 'tp' || status === 'fp';
}

export function evaluate(
  snapshot: AnalysisSnapshot,
  paramsByCat: Record<number, ClassParams>,
  opts: TuningOptions & { prepared?: Map<number, PreparedClass> } = {},
): TuningEval {
  const matchIou = opts.matchIou ?? 0.5;
  const prepared = new Map<number, PreparedClass>();
  for (const cat of snapshot.categories) {
    prepared.set(
      cat.id,
      opts.prepared?.get(cat.id) ??
        prepareClass(snapshot, cat.id, paramsByCat[cat.id] ?? {}, matchIou),
    );
  }

  // Images are NG when they carry at least one non-crowd GT of any class.
  const ngImageIds = new Set<number>();
  for (const g of snapshot.gts) if (g[6] !== 1) ngImageIds.add(g[0]);
  const okImageIds = new Set<number>(
    snapshot.images.map((im) => im.id).filter((id) => !ngImageIds.has(id)),
  );

  // Per image, which classes have a kept detection at their threshold; and
  // per class, which images have one. Both are reused by the image-level
  // pass below — rescanning the det list per (image, class) is O(images x
  // dets), which does not scale to production val sets.
  const keptCatsByImage = new Map<number, Set<number>>();
  const keptScoreByImage = new Map<number, number>();
  const keptImagesByCat = new Map<number, Set<number>>();
  const perClass: ClassEval[] = [];
  const fnGts: FnGt[] = [];
  const fpDets: FpDet[] = [];

  let totGt = 0, totTp = 0, totFn = 0, totFp = 0;

  for (const cat of snapshot.categories) {
    const prep = prepared.get(cat.id)!;
    const t = paramsByCat[cat.id]?.scoreThreshold ?? 0;

    const keptDets = prep.dets.filter((d) => isKept(d.status) && d.score >= t);
    const keptImages = new Set<number>();
    keptImagesByCat.set(cat.id, keptImages);
    for (const d of keptDets) {
      keptImages.add(d.imageId);
      const cats = keptCatsByImage.get(d.imageId) ?? new Set<number>();
      cats.add(cat.id);
      keptCatsByImage.set(d.imageId, cats);
      keptScoreByImage.set(d.imageId, Math.max(keptScoreByImage.get(d.imageId) ?? 0, d.score));
    }

    const tp = prep.gts.filter((g) => g.matchScore !== null && g.matchScore >= t).length;
    const fn = prep.gts.length - tp;
    const fp = keptDets.filter((d) => d.status === 'fp').length;
    totGt += prep.gts.length; totTp += tp; totFn += fn; totFp += fp;

    for (const g of prep.gts) {
      if (g.matchScore === null || g.matchScore < t) {
        fnGts.push({ imageId: g.imageId, catId: cat.id, x: g.x, y: g.y, w: g.w, h: g.h });
      }
    }
    for (const d of keptDets) {
      if (d.status === 'fp') {
        fpDets.push({ imageId: d.imageId, catId: cat.id, x: d.x, y: d.y, w: d.w, h: d.h, score: d.score });
      }
    }

    const gtImages = prep.gtImageIds.size;
    let imgMisclass = 0;
    for (const imgId of ngImageIds) {
      if (!prep.gtImageIds.has(imgId) && keptImages.has(imgId)) imgMisclass++;
    }
    let imgOverkillOk = 0;
    for (const imgId of okImageIds) if (keptImages.has(imgId)) imgOverkillOk++;

    perClass.push({
      catId: cat.id,
      name: cat.name,
      gtInstances: prep.gts.length,
      tp, fn, fp,
      recall: prep.gts.length > 0 ? tp / prep.gts.length : null,
      precision: tp + fp > 0 ? tp / (tp + fp) : null,
      gtImages,
      imgUnderkill: 0, // filled below once every class's kept set is known
      imgUnderkillEscaped: 0,
      imgOverkillOk,
      imgMisclass,
      underkillRate: null,
      overkillRate: okImageIds.size > 0 ? imgOverkillOk / okImageIds.size : null,
    });
  }

  // Second pass: image-level stats need every class's kept set.
  const underkillImages: UnderkillImage[] = [];
  let underkill = 0;
  const underkillByCat = new Map<number, number>();
  const escapedByCat = new Map<number, number>();
  for (const imgId of ngImageIds) {
    const missedCatIds = snapshot.categories
      .filter((c) => prepared.get(c.id)!.gtImageIds.has(imgId))
      .filter((c) => !keptImagesByCat.get(c.id)!.has(imgId))
      .map((c) => c.id);
    const anyKept = (keptCatsByImage.get(imgId)?.size ?? 0) > 0;
    if (missedCatIds.length === 0) continue;
    for (const c of missedCatIds) {
      underkillByCat.set(c, (underkillByCat.get(c) ?? 0) + 1);
      if (!anyKept) escapedByCat.set(c, (escapedByCat.get(c) ?? 0) + 1);
    }
    const escaped = !anyKept;
    if (escaped) underkill++;
    underkillImages.push({ imageId: imgId, missedCatIds, escaped });
  }
  for (const row of perClass) {
    row.imgUnderkill = underkillByCat.get(row.catId) ?? 0;
    row.imgUnderkillEscaped = escapedByCat.get(row.catId) ?? 0;
    row.underkillRate = row.gtImages > 0 ? row.imgUnderkill / row.gtImages : null;
  }

  const overkillImages: OverkillImage[] = [];
  let overkill = 0;
  for (const imgId of okImageIds) {
    const cats = keptCatsByImage.get(imgId);
    if (!cats || cats.size === 0) continue;
    overkill++;
    overkillImages.push({
      imageId: imgId,
      catIds: [...cats],
      maxScore: keptScoreByImage.get(imgId) ?? 0,
    });
  }

  return {
    perClass,
    image: {
      total: snapshot.images.length,
      ngImages: ngImageIds.size,
      okImages: okImageIds.size,
      underkill,
      overkill,
      underkillRate: ngImageIds.size > 0 ? underkill / ngImageIds.size : null,
      overkillRate: okImageIds.size > 0 ? overkill / okImageIds.size : null,
    },
    instances: {
      gt: totGt, tp: totTp, fn: totFn, fp: totFp,
      recall: totGt > 0 ? totTp / totGt : null,
      precision: totTp + totFp > 0 ? totTp / (totTp + totFp) : null,
    },
    underkillImages,
    overkillImages,
    fnGts,
    fpDets,
  };
}

// ---------------------------------------------------------------------------
// sweepClass — threshold sweep + score histograms for one class
// ---------------------------------------------------------------------------

export interface SweepPoint {
  t: number;
  tp: number;
  fn: number;
  fp: number;
  imgUnderkill: number;
  imgOverkillOk: number;
}

export interface ClassSweep {
  points: SweepPoint[];
  /** Score distributions in 20 bins over [floor, 1]. */
  tpHist: number[];
  fpHist: number[];
  histFloor: number;
}

/** Index of the first element >= `t` in an ascending-sorted array. */
function lowerBound(sorted: number[], t: number): number {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] < t) lo = mid + 1; else hi = mid;
  }
  return lo;
}

export function sweepClass(
  snapshot: AnalysisSnapshot,
  prepared: PreparedClass,
  okImageIds: Set<number>,
  floor: number,
  step = 0.01,
): ClassSweep {
  const start = Math.max(0, Math.min(1, floor));
  const points: SweepPoint[] = [];

  // Sorted score lists let each threshold be answered with a binary search
  // instead of a full det rescan — a ~100-step sweep over keep_top_k-scale
  // detections would otherwise be 100x the matching pass.
  const matchScores = prepared.gts
    .filter((g) => g.matchScore !== null)
    .map((g) => g.matchScore!)
    .sort((a, b) => a - b);
  const fpScores = prepared.dets
    .filter((d) => d.status === 'fp')
    .map((d) => d.score)
    .sort((a, b) => a - b);

  // Per-image max kept-det score (kept = tp|fp; ignored dets don't count).
  const maxKeptByImage = new Map<number, number>();
  for (const d of prepared.dets) {
    if (!isKept(d.status)) continue;
    const cur = maxKeptByImage.get(d.imageId);
    if (cur === undefined || d.score > cur) maxKeptByImage.set(d.imageId, d.score);
  }
  // GT images without any kept det get -1 so they count as underkill at
  // every threshold; OK images without kept dets are simply absent.
  const gtImageMaxima = [...prepared.gtImageIds]
    .map((id) => maxKeptByImage.get(id) ?? -1)
    .sort((a, b) => a - b);
  const okImageMaxima = [...okImageIds]
    .filter((id) => maxKeptByImage.has(id))
    .map((id) => maxKeptByImage.get(id)!)
    .sort((a, b) => a - b);

  for (let t = start; t <= 1 + 1e-9; t += step) {
    const tt = Math.min(1, Math.round(t * 100) / 100);
    const tp = matchScores.length - lowerBound(matchScores, tt);
    const fp = fpScores.length - lowerBound(fpScores, tt);
    const imgUnderkill = lowerBound(gtImageMaxima, tt);
    const imgOverkillOk = okImageMaxima.length - lowerBound(okImageMaxima, tt);
    points.push({ t: tt, tp, fn: prepared.gts.length - tp, fp, imgUnderkill, imgOverkillOk });
  }

  const bins = 20;
  const tpHist = new Array(bins).fill(0);
  const fpHist = new Array(bins).fill(0);
  const binOf = (s: number) => Math.min(bins - 1, Math.max(0, Math.floor(((s - start) / (1 - start || 1)) * bins)));
  for (const g of prepared.gts) if (g.matchScore !== null) tpHist[binOf(g.matchScore)]++;
  for (const d of prepared.dets) if (d.status === 'fp') fpHist[binOf(d.score)]++;

  return { points, tpHist, fpHist, histFloor: start };
}

// ---------------------------------------------------------------------------
// suggestThresholds
// ---------------------------------------------------------------------------

export interface SuggestedThreshold {
  catId: number;
  scoreThreshold: number;
  /** True when even the score floor already exceeds the underkill target. */
  infeasible: boolean;
  achievedRate: number;
}

/**
 * Pick, per class, the HIGHEST threshold (>= floor) whose underkill rate is
 * still within `maxUnderkillRate` — i.e. minimise overkill subject to an
 * underkill budget. `basis` selects the rate: 'image' (missed GT images /
 * GT images) or 'instance' (FN / GT instances).
 */
export function suggestThresholds(
  snapshot: AnalysisSnapshot,
  prepared: Map<number, PreparedClass>,
  opts: {
    basis?: 'image' | 'instance';
    maxUnderkillRate?: number;
    floor?: number;
    step?: number;
  } = {},
): SuggestedThreshold[] {
  const basis = opts.basis ?? 'image';
  const target = opts.maxUnderkillRate ?? 0;
  const floor = opts.floor ?? snapshot.effective.nms?.scoreThreshold ?? 0;
  const step = opts.step ?? 0.01;
  const ngImageIds = new Set<number>();
  for (const g of snapshot.gts) if (g[6] !== 1) ngImageIds.add(g[0]);
  const okImageIds = new Set(
    snapshot.images.map((im) => im.id).filter((id) => !ngImageIds.has(id)),
  );

  return snapshot.categories.map((cat) => {
    const prep = prepared.get(cat.id) ?? prepareClass(snapshot, cat.id, {}, 0.5);
    const sweep = sweepClass(snapshot, prep, okImageIds, floor, step);
    const denom = basis === 'image' ? prep.gtImageIds.size : prep.gts.length;

    const rateOf = (p: SweepPoint) =>
      denom === 0 ? 0 : (basis === 'image' ? p.imgUnderkill : p.fn) / denom;

    // Highest t first → first feasible point minimises overkill.
    const feasible = [...sweep.points].reverse().find((p) => rateOf(p) <= target + 1e-9);
    if (feasible) {
      return { catId: cat.id, scoreThreshold: feasible.t, infeasible: false, achievedRate: rateOf(feasible) };
    }
    const floorPoint = sweep.points[0];
    return {
      catId: cat.id,
      scoreThreshold: floorPoint ? floorPoint.t : floor,
      infeasible: true,
      achievedRate: floorPoint ? rateOf(floorPoint) : 0,
    };
  });
}

// ---------------------------------------------------------------------------
// baselineParams
// ---------------------------------------------------------------------------

/**
 * The "as deployed today" column: every class at the deployment
 * `draw_threshold` with no area filter and the model's own NMS IoU.
 */
export function baselineParams(
  snapshot: AnalysisSnapshot,
  drawThreshold?: number,
): Record<number, ClassParams> {
  const t = drawThreshold ?? snapshot.effective.drawThreshold;
  const out: Record<number, ClassParams> = {};
  for (const cat of snapshot.categories) {
    out[cat.id] = {
      scoreThreshold: t,
      minArea: 0,
      minSide: 0,
      nmsIou: snapshot.effective.nms?.nmsThreshold ?? null,
    };
  }
  return out;
}

/** Score floor below which the model emitted nothing (NMS score_threshold). */
export function scoreFloor(snapshot: AnalysisSnapshot): number {
  return snapshot.effective.nms?.scoreThreshold ?? 0;
}
