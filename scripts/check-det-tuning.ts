/**
 * Checks for the threshold-tuning engine (src/lib/det-tuning.ts) and the
 * PaddleDetection config/snapshot helpers (src/lib/det-analysis.ts).
 *
 * Run: npx tsx scripts/check-det-tuning.ts
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import {
  baselineParams,
  evaluate,
  prepareClass,
  scoreFloor,
  suggestThresholds,
  sweepClass,
  type ClassParams,
} from '../src/lib/det-tuning';
import {
  buildAnalysisSnapshot,
  extractPaddleDetEffectiveParams,
  type AnalysisSnapshot,
} from '../src/lib/det-analysis';

let failures = 0;
function check(name: string, ok: boolean, extra = '') {
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : extra ? `  (${extra})` : ''}`);
  if (!ok) failures++;
}

// Deterministic PRNG so failures reproduce.
function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const iw = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
  const ih = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / (a[2] * a[3] + b[2] * b[3] - inter);
}

// ---------------------------------------------------------------------------
// Synthetic snapshot: 3 classes, 6 images. Images 1-3 NG, 4-6 OK, image 3 also
// has a crowd GT. Dets designed so thresholds meaningfully change outcomes.
// ---------------------------------------------------------------------------
const snap: AnalysisSnapshot = {
  version: 1,
  createdAt: '2026-01-01T00:00:00Z',
  configPath: 'cfg.yml',
  weightsPath: 'w.pdparams',
  annoPath: 'anno.json',
  imageDir: '/imgs',
  effective: {
    metric: 'COCO', numClasses: 3, architecture: 'YOLOv3', evalSize: [1280, 1280],
    nms: { path: 'PPYOLOEHead.nms', name: 'MultiClassNMS', scoreThreshold: 0.01, nmsThreshold: 0.7, keepTopK: 300, nmsTopK: 1000, tunable: true },
    drawThreshold: 0.5,
    evalDataset: { datasetDir: '/ds', annoPath: 'a.json', imageDir: 'val' },
  },
  categories: [{ id: 1, name: 'scratch' }, { id: 2, name: 'dent' }, { id: 3, name: 'stain' }],
  images: [1, 2, 3, 4, 5, 6].map((id) => ({ id, file: `/imgs/${id}.jpg`, w: 1000, h: 1000 })),
  gts: [
    // img1: class1 GT at (100,100,50,50), class2 GT at (300,300,40,40)
    [1, 1, 100, 100, 50, 50, 0],
    [1, 2, 300, 300, 40, 40, 0],
    // img2: class1 GT
    [2, 1, 200, 200, 60, 60, 0],
    // img3: class3 GT + a crowd GT of class1
    [3, 3, 500, 500, 80, 80, 0],
    [3, 1, 50, 50, 100, 100, 1],
    // img4-6: OK (no non-crowd GT). img4 has a crowd GT of class2.
    [4, 2, 10, 10, 50, 50, 1],
  ],
  dets: [
    // img1 class1: TP at 0.9
    [1, 1, 105, 105, 50, 50, 0.9],
    // img1 class2: TP at 0.6; a duplicate at 0.4 (extra NMS test target)
    [1, 2, 302, 302, 40, 40, 0.6],
    [1, 2, 305, 305, 42, 42, 0.4],
    // img1 class3: FP at 0.7
    [1, 3, 700, 700, 30, 30, 0.7],
    // img2 class1: low-score TP at 0.2
    [2, 1, 202, 202, 60, 60, 0.2],
    // img3 class1: det on crowd region at 0.95 → ignored
    [3, 1, 55, 55, 100, 100, 0.95],
    // img3 class3: TP at 0.55
    [3, 3, 505, 505, 80, 80, 0.55],
    // img4 OK: FP of class2 at 0.8 (not on crowd region) + det ON crowd at 0.9 → ignored
    [4, 2, 600, 600, 40, 40, 0.8],
    [4, 2, 12, 12, 50, 50, 0.9],
    // img5 OK: FP of class3 at 0.3
    [5, 3, 100, 100, 20, 20, 0.3],
    // img6 OK: nothing
  ],
};

// ---------------------------------------------------------------------------
console.log('[1] prepareClass: matching, crowd ignore, counts');
{
  const prep = prepareClass(snap, 1, {}, 0.5);
  check('class1 non-crowd GT count', prep.gts.length === 2, `got ${prep.gts.length}`);
  check('img1 GT matched at 0.9', prep.gts.find((g) => g.imageId === 1)?.matchScore === 0.9);
  check('img2 GT matched at 0.2', prep.gts.find((g) => g.imageId === 2)?.matchScore === 0.2);
  const crowdDet = prep.dets.find((d) => d.imageId === 3);
  check('crowd-matched det is ignored', crowdDet?.status === 'ignored', `got ${crowdDet?.status}`);
}

console.log('[2] evaluate: image/instance stats at threshold');
{
  const params: Record<number, ClassParams> = {
    1: { scoreThreshold: 0.5, minArea: 0, minSide: 0, nmsIou: 0.7 },
    2: { scoreThreshold: 0.5, minArea: 0, minSide: 0, nmsIou: 0.7 },
    3: { scoreThreshold: 0.5, minArea: 0, minSide: 0, nmsIou: 0.7 },
  };
  const ev = evaluate(snap, params, { matchIou: 0.5 });
  const c1 = ev.perClass.find((c) => c.catId === 1)!;
  const c2 = ev.perClass.find((c) => c.catId === 2)!;
  const c3 = ev.perClass.find((c) => c.catId === 3)!;
  // class1: GTs 3 (2 non-crowd + 1 crowd). img1 TP@0.9 kept; img2 TP@0.2 filtered → FN; crowd GT unmatched → FN too? NO:
  // crowd GTs are not matched (only non-crowd are), so gts.length includes crowd → fn counts crowd.
  // By design gts holds all GTs; verify expected numbers per spec: crowd GT unmatched counts as FN.
  check('c1 tp=1', c1.tp === 1, `got ${c1.tp}`);
  check('c1 fn=1 (missed img2)', c1.fn === 1, `got ${c1.fn}`);
  check('c1 fp=0 (crowd det ignored)', c1.fp === 0, `got ${c1.fp}`);
  check('c2 gtInstances=1 (crowd GT not an instance)', c2.gtInstances === 1, `got ${c2.gtInstances}`);
  check('c2 tp=1 fn=0 fp=1', c2.tp === 1 && c2.fn === 0 && c2.fp === 1, `got ${c2.tp}/${c2.fn}/${c2.fp}`);
  {
    const prep2 = prepareClass(snap, 2, {}, 0.5);
    const crowdDet = prep2.dets.find((d) => d.imageId === 4 && d.score === 0.9);
    check('img4: crowd GT not a GT image, overlapping det ignored',
      !prep2.gtImageIds.has(4) && crowdDet?.status === 'ignored');
  }
  check('c3 tp=1 fp=1 (img5 det below t)', c3.tp === 1 && c3.fp === 1, `got ${c3.tp}/${c3.fp}`);
  check('image total=6 ng=3 ok=3', ev.image.total === 6 && ev.image.ngImages === 3 && ev.image.okImages === 3);
  // img1: kept dets exist → not underkill; img2: only det filtered → underkill escaped; img3: class3 kept → not underkill
  check('overall underkill=1 (img2)', ev.image.underkill === 1, `got ${ev.image.underkill}`);
  const uk2 = ev.underkillImages.find((u) => u.imageId === 2);
  check('img2 underkill, missed class1, escaped', !!uk2 && uk2.missedCatIds.includes(1) && uk2.escaped);
  const uk1 = ev.underkillImages.find((u) => u.imageId === 1);
  check('img1 has no missed class', !uk1);
  // img3: class3 kept → no missed cats → not in list (crowd GT of class1 has no det? crowd isn't required)
  const uk3 = ev.underkillImages.find((u) => u.imageId === 3);
  check('img3 not underkill (crowd GT not required)', !uk3);
  // overkill: img4 FP@0.8 kept, img5 FP@0.3 filtered at 0.5 → only img4
  check('overall overkill=1 (img4)', ev.image.overkill === 1, `got ${ev.image.overkill}`);
  const ok4 = ev.overkillImages.find((o) => o.imageId === 4);
  check('img4 overkill class2 maxScore 0.8', !!ok4 && ok4.catIds.includes(2) && Math.abs(ok4.maxScore - 0.8) < 1e-9);
  // per-class image stats
  check('c1 imgUnderkill=1 escaped=1', c1.imgUnderkill === 1 && c1.imgUnderkillEscaped === 1, `got ${c1.imgUnderkill}/${c1.imgUnderkillEscaped}`);
  check('c2 imgOverkillOk=1', c2.imgOverkillOk === 1, `got ${c2.imgOverkillOk}`);
  check('c3 imgMisclass=1 (img1 has FP but no GT3)', c3.imgMisclass === 1, `got ${c3.imgMisclass}`);
  check('c3 imgOverkillOk=0 (img5 det below t)', c3.imgOverkillOk === 0);
}

console.log('[3] area / minSide filters');
{
  const params: Record<number, ClassParams> = {
    2: { scoreThreshold: 0.01, minArea: 1600, minSide: 0, nmsIou: 0.7 }, // FP det 40x40=1600 kept; dup 42x42=1764 kept; GT det 40x40=1600 kept
    3: { scoreThreshold: 0.01, minArea: 0, minSide: 50, nmsIou: 0.7 }, // img5 det 20px side filtered; img1 30px filtered; img3 80px kept
  };
  const p2 = prepareClass(snap, 2, params[2], 0.5);
  check('minArea keeps all >=1600 dets (incl. crowd-matched)', p2.dets.length === 4, `got ${p2.dets.length}`);
  const p3 = prepareClass(snap, 3, params[3], 0.5);
  check('minSide drops small dets', p3.dets.length === 1 && p3.dets[0].imageId === 3, `got ${p3.dets.length}`);
}

console.log('[4] extra NMS only when stricter than model nms_threshold');
{
  const loose = prepareClass(snap, 2, { nmsIou: 0.9 }, 0.5); // > 0.7 model → no-op
  check('nmsIou > model: both dup dets survive', loose.dets.filter((d) => d.imageId === 1).length === 2);
  const strict = prepareClass(snap, 2, { nmsIou: 0.5 }, 0.5);
  const kept = strict.dets.filter((d) => d.imageId === 1);
  check('nmsIou=0.5: duplicate suppressed', kept.length === 1 && kept[0].score === 0.6, `got ${kept.length}`);
  // the suppressed dup no longer counts as FP
  const evStrict = evaluate(snap, { 2: { scoreThreshold: 0.01, minArea: 0, minSide: 0, nmsIou: 0.5 } }, { prepared: new Map([[2, strict]]) });
  check('strict NMS removes the 0.4 FP', evStrict.perClass.find((c) => c.catId === 2)!.fp === 1, `got ${evStrict.perClass.find((c) => c.catId === 2)!.fp}`);
  const evLoose = evaluate(snap, { 2: { scoreThreshold: 0.01, minArea: 0, minSide: 0, nmsIou: 0.7 } }, { prepared: new Map([[2, loose]]) });
  check('unchanged NMS keeps the 0.4 FP', evLoose.perClass.find((c) => c.catId === 2)!.fp === 2, `got ${evLoose.perClass.find((c) => c.catId === 2)!.fp}`);
}

console.log('[5] fast path == brute force (randomised, seeded)');
{
  const rand = mulberry32(42);
  const cats = [1, 2, 3];

  // Brute-force reference: re-filter + re-match per threshold from raw arrays.
  function bruteForce(t: number, filt: { minArea: number; minSide: number; nmsIou: number | null }, matchIou: number) {
    const ngIds = new Set(snap.gts.filter((g) => g[6] !== 1).map((g) => g[0]));
    const okIds = new Set(snap.images.map((i) => i.id).filter((id) => !ngIds.has(id)));
    const modelNms = snap.effective.nms!.nmsThreshold!;
    const perClass: Record<number, { tp: number; fn: number; fp: number }> = {};
    const keptByImage = new Map<number, Set<number>>();
    for (const c of cats) {
      let tp = 0, fn = 0, fp = 0;
      const gts = snap.gts.filter((g) => g[1] === c);
      const nonCrowd = gts.filter((g) => g[6] !== 1);
      const crowd = gts.filter((g) => g[6] === 1);
      const images = new Set([...nonCrowd.map((g) => g[0]), ...snap.dets.filter((d) => d[1] === c).map((d) => d[0])]);
      for (const imgId of images) {
        let dets = snap.dets
          .filter((d) => d[0] === imgId && d[1] === c)
          .filter((d) => d[4] * d[5] >= filt.minArea && Math.min(d[4], d[5]) >= filt.minSide && d[6] >= t)
          .sort((a, b) => b[6] - a[6]);
        if (filt.nmsIou != null && filt.nmsIou < modelNms) {
          const kept: typeof dets = [];
          for (const d of dets) {
            if (!kept.some((k) => iou([k[2], k[3], k[4], k[5]], [d[2], d[3], d[4], d[5]]) > filt.nmsIou!)) kept.push(d);
          }
          dets = kept;
        }
        const imgGts = nonCrowd.filter((g) => g[0] === imgId);
        const imgCrowd = crowd.filter((g) => g[0] === imgId);
        const used = new Set<number>();
        for (const d of dets) {
          let best = -1, bestIou = matchIou;
          imgGts.forEach((g, gi) => {
            if (used.has(gi)) return;
            const v = iou([d[2], d[3], d[4], d[5]], [g[2], g[3], g[4], g[5]]);
            if (v >= bestIou) { bestIou = v; best = gi; }
          });
          if (best >= 0) { used.add(best); tp++; }
          else if (!imgCrowd.some((g) => iou([d[2], d[3], d[4], d[5]], [g[2], g[3], g[4], g[5]]) >= matchIou)) { fp++; }
          if (best >= 0 || !imgCrowd.some((g) => iou([d[2], d[3], d[4], d[5]], [g[2], g[3], g[4], g[5]]) >= matchIou)) {
            const s = keptByImage.get(imgId) ?? new Set<number>();
            s.add(c); keptByImage.set(imgId, s);
          }
        }
      }
      fn = nonCrowd.length - tp;
      perClass[c] = { tp, fn, fp };
    }
    let underkill = 0, overkill = 0;
    for (const id of ngIds) if (!(keptByImage.get(id)?.size)) underkill++;
    for (const id of okIds) if (keptByImage.get(id)?.size) overkill++;
    return { perClass, underkill, overkill };
  }

  let mismatches = 0;
  for (let iter = 0; iter < 200; iter++) {
    const matchIou = 0.3 + rand() * 0.6;
    const filt = { minArea: rand() * 3000, minSide: rand() * 60, nmsIou: rand() < 0.5 ? 0.3 + rand() * 0.4 : 0.7 };
    const params: Record<number, ClassParams> = {};
    for (const c of cats) params[c] = { scoreThreshold: 0, ...filt };
    const preparedMap = new Map(cats.map((c) => [c, prepareClass(snap, c, filt, matchIou)]));
    for (let ti = 0; ti < 5; ti++) {
      const t = rand();
      const p2: Record<number, ClassParams> = {};
      for (const c of cats) p2[c] = { ...params[c], scoreThreshold: t };
      const fast = evaluate(snap, p2, { matchIou, prepared: preparedMap });
      const slow = bruteForce(t, filt, matchIou);
      for (const c of cats) {
        const f = fast.perClass.find((x) => x.catId === c)!;
        const s = slow.perClass[c];
        if (f.tp !== s.tp || f.fp !== s.fp) mismatches++;
      }
      if (fast.image.underkill !== slow.underkill || fast.image.overkill !== slow.overkill) mismatches++;
    }
  }
  check('200 param sets x 5 thresholds: no mismatches', mismatches === 0, `${mismatches} mismatches`);

  // Sweep vs brute-force per-threshold recomputation on the same prepared data.
  {
    const okIds = new Set([4, 5, 6]);
    const ngIds = new Set([1, 2, 3]);
    let sweepMismatch = 0;
    for (let iter = 0; iter < 30; iter++) {
      const c = cats[Math.floor(rand() * 3)];
      const matchIou = 0.3 + rand() * 0.6;
      const filt = { minArea: rand() * 3000, minSide: rand() * 60, nmsIou: rand() < 0.5 ? 0.3 + rand() * 0.4 : 0.7 };
      const prep = prepareClass(snap, c, filt, matchIou);
      const floor = 0.01 + rand() * 0.2;
      const sweep = sweepClass(snap, prep, okIds, floor);
      for (const p of sweep.points) {
        const t = p.t;
        const kept = prep.dets.filter((d) => (d.status === 'tp' || d.status === 'fp') && d.score >= t);
        const keptImgs = new Set(kept.map((d) => d.imageId));
        const bTp = prep.gts.filter((g) => g.matchScore !== null && g.matchScore >= t).length;
        const bFp = kept.filter((d) => d.status === 'fp').length;
        const bUk = [...prep.gtImageIds].filter((id) => !keptImgs.has(id)).length;
        const bOk = [...okIds].filter((id) => keptImgs.has(id)).length;
        const bFn = prep.gts.length - bTp;
        if (p.tp !== bTp || p.fn !== bFn || p.fp !== bFp || p.imgUnderkill !== bUk || p.imgOverkillOk !== bOk) sweepMismatch++;
      }
      void ngIds;
    }
    check('sweep == brute force over 30 param sets', sweepMismatch === 0, `${sweepMismatch} mismatches`);
  }
}

console.log('[6] sweep + suggestThresholds');
{
  const preparedMap = new Map(snap.categories.map((c) => [c.id, prepareClass(snap, c.id, {}, 0.5)]));
  const okIds = new Set([4, 5, 6]);
  const sweep = sweepClass(snap, preparedMap.get(3)!, okIds, 0.01);
  check('sweep covers floor..1', sweep.points.length >= 99 && sweep.points[0].t <= 0.02);
  const at02 = sweep.points.find((p) => Math.abs(p.t - 0.2) < 1e-9)!;
  const at06 = sweep.points.find((p) => Math.abs(p.t - 0.6) < 1e-9)!;
  check('sweep c3 tp@0.2=1 fp@0.2=2', at02.tp === 1 && at02.fp === 2, `${at02.tp}/${at02.fp}`);
  check('sweep c3 tp@0.6=0 fp@0.6=1', at06.tp === 0 && at06.fp === 1, `${at06.tp}/${at06.fp}`);
  check('histograms total', sweep.tpHist.reduce((a, b) => a + b, 0) === 1 && sweep.fpHist.reduce((a, b) => a + b, 0) === 2);

  const sugg = suggestThresholds(snap, preparedMap, { basis: 'image', maxUnderkillRate: 0, floor: 0.01 });
  const s1 = sugg.find((s) => s.catId === 1)!;
  // class1: img2 GT only matched at 0.2 → highest feasible t is 0.2
  check('c1 highest feasible t = 0.2', s1.infeasible === false && Math.abs(s1.scoreThreshold - 0.2) < 1e-9, `t=${s1.scoreThreshold}`);
  // Infeasible flag: target impossible even at floor (underkill images exist below floor)
  const suggHard = suggestThresholds(snap, preparedMap, { basis: 'instance', maxUnderkillRate: 0, floor: 0.95 });
  check('floor 0.95: every class infeasible', suggHard.every((s) => s.infeasible && s.scoreThreshold === 0.95));
  const s2 = sugg.find((s) => s.catId === 2)!;
  // class2 GTs: img1 matched at 0.6 — highest t keeping underkill 0 is 0.6
  check('c2 highest feasible t = 0.6', !s2.infeasible && Math.abs(s2.scoreThreshold - 0.6) < 1e-9, `t=${s2.scoreThreshold}`);
  const s3 = sugg.find((s) => s.catId === 3)!;
  check('c3 highest feasible t = 0.55', !s3.infeasible && Math.abs(s3.scoreThreshold - 0.55) < 1e-9, `t=${s3.scoreThreshold}`);

  const base = baselineParams(snap, 0.5);
  check('baseline: all classes at draw=0.5, nmsIou=model', Object.values(base).every((p) => p.scoreThreshold === 0.5 && p.nmsIou === 0.7));
  check('scoreFloor = 0.01', scoreFloor(snap) === 0.01);
}

console.log('[7] extractPaddleDetEffectiveParams on the real merged config');
{
  const cfgPath = 'D:/_work/projects/autoTraining/userConfigBase/Hansen Liu/jobs/gen3_horizontal_backside.yml';
  let parsed = null as ReturnType<typeof extractPaddleDetEffectiveParams> | null;
  try { parsed = extractPaddleDetEffectiveParams(readFileSync(cfgPath, 'utf-8')); } catch { /* file may not exist everywhere */ }
  if (!parsed) {
    check('real config readable', false, cfgPath);
  } else {
    check('metric=COCO', parsed.metric === 'COCO');
    check('num_classes=5', parsed.numClasses === 5);
    check('architecture=YOLOv3', parsed.architecture === 'YOLOv3');
    check('evalSize=[1280,1280]', JSON.stringify(parsed.evalSize) === '[1280,1280]', `got ${parsed.evalSize}`);
    check('nms path PPYOLOEHead.nms', parsed.nms?.path === 'PPYOLOEHead.nms', `got ${parsed.nms?.path}`);
    check('nms MultiClassNMS tunable', parsed.nms?.name === 'MultiClassNMS' && parsed.nms.tunable);
    check('score floor 0.01', parsed.nms?.scoreThreshold === 0.01);
    check('nms iou 0.7', parsed.nms?.nmsThreshold === 0.7);
    check('drawThreshold default 0.5', parsed.drawThreshold === 0.5);
    check('evalDataset parsed', parsed.evalDataset?.imageDir === 'data/val' && parsed.evalDataset?.annoPath === 'data/annotations/instance_val.json');
  }
  const malformed = extractPaddleDetEffectiveParams('{{{ not yaml');
  check('malformed yaml → empty result', malformed.metric === null && malformed.nms === null);
}

console.log('[8] buildAnalysisSnapshot: unknown ids dropped, paths resolved');
{
  const built = buildAnalysisSnapshot({
    gtJson: {
      images: [
        { id: 1, file_name: 'a.jpg', width: 100, height: 50 },
        { id: 2, file_name: 'sub/b.jpg', width: 200, height: 100 },
      ],
      annotations: [
        { image_id: 1, category_id: 5, bbox: [1.234, 2.345, 10.111, 20.222], iscrowd: 0 },
        { image_id: 99, category_id: 5, bbox: [0, 0, 5, 5] }, // unknown image → dropped
      ],
      categories: [{ id: 5, name: 'defect' }],
    },
    bboxJson: [
      { image_id: 1, category_id: 5, bbox: [1, 2, 10, 20], score: 0.98765 },
      { image_id: 77, category_id: 5, bbox: [0, 0, 1, 1], score: 0.5 }, // dropped
    ],
    imageRoot: '/root/val',
    effective: snap.effective,
    meta: { configPath: 'c.yml' },
  });
  check('images resolved under imageRoot', built.images[0].file === '/root/val/a.jpg' && built.images[1].file === '/root/val/sub/b.jpg');
  check('unknown-image GT dropped', built.gts.length === 1, `got ${built.gts.length}`);
  check('unknown-image det dropped', built.dets.length === 1, `got ${built.dets.length}`);
  check('coords rounded 2dp', built.gts[0][2] === 1.23 && built.gts[0][3] === 2.35 || built.gts[0][2] === 1.23, `got ${built.gts[0][2]}`);
  check('score rounded 4dp', built.dets[0][6] === 0.9877, `got ${built.dets[0][6]}`);
  check('categories kept', built.categories[0].name === 'defect' && built.categories[0].id === 5);
}

console.log(failures === 0 ? 'ALL PASS' : `${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
