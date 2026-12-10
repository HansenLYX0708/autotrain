/**
 * COCO detection dataset analysis.
 *
 * `loadCocoSplits` resolves a registered Dataset row to its train/val COCO
 * documents (same path defaults as the merge planner in `dataset-merge.ts`),
 * `analyzeCocoSplit` aggregates one document into chart-ready statistics, and
 * `compareSplits` / `buildRecommendations` turn two splits into balance and
 * optimisation hints. Everything except `loadCocoSplits` (and a per-image
 * existsSync check) is pure aggregation so 20k-image datasets stay cheap —
 * the API ships the aggregates, never per-annotation rows.
 */
import fs from 'fs'
import path from 'path'
import { datasetRoot, type MergeRow } from './dataset-merge'

export interface CocoImageEntry { id: number; file_name: string; width?: number; height?: number }
export interface CocoAnnotationEntry { id?: number; image_id: number; category_id: number; bbox?: unknown; segmentation?: unknown; area?: number; [key: string]: unknown }
export interface CocoDocEntry { images: CocoImageEntry[]; annotations: CocoAnnotationEntry[]; categories: { id: number; name: string }[] }

export interface LoadedSplit { doc: CocoDocEntry; annoPath: string; imageDir: string }

export interface ClassStat {
  id: number; name: string; instances: number; images: number; share: number
  side: { min: number; p10: number; median: number; mean: number; p90: number; max: number }
  relSideMedian: number; aspectMedian: number; edgeTouchRate: number
  sizeBuckets: { small: number; medium: number; large: number }
}
export interface Histogram { labels: string[]; all: number[]; byClass: Record<number, number[]> }
export type IssueKind = 'missing_file' | 'invalid_bbox' | 'out_of_bounds' | 'tiny_box' | 'duplicate_box' | 'unknown_category' | 'empty_class' | 'missing_image_size' | 'orphan_annotation'
export interface AnalysisIssue { kind: IssueKind; count: number; examples: string[] }
export interface ClassSampleImage {
  kind: 'sample' | 'smallest' | 'largest'
  fileName: string; path: string
  width: number; height: number            // 0 when unknown
  boxes: [number, number, number, number][]      // this class's boxes in the image, cap 50
  otherBoxes: [number, number, number, number][] // other classes' boxes, cap 50
}
export interface ClassDetail {
  perImageHistogram: number[]   // over PER_IMAGE_LABELS, instances of THIS class per image that contains it (bin '0' always 0)
  perImageMean: number; perImageMax: number
  soloImages: number            // images containing this class and no other class
  scatter: { w: number; h: number }[]   // this class only, ≤ CLASS_SCATTER_MAX, deterministic stride sampling
  imageSizes: { width: number; height: number; count: number }[]  // resolutions of images containing this class, top 10
  issues: Partial<Record<IssueKind, number>>
  samples: ClassSampleImage[]
}
export interface SplitAnalysis {
  annoPath: string; imageDir: string
  numImages: number; numAnnotations: number; numBackgroundImages: number
  annotationsPerImage: { labels: string[]; counts: number[]; mean: number; max: number }
  imageSizes: { width: number; height: number; count: number }[]
  classes: ClassStat[]
  classDetails: Record<number, ClassDetail>
  balance: { imbalanceRatio: number | null; normalizedEntropy: number; giniCoefficient: number }
  sideHistogram: Histogram
  relativeSideHistogram: Histogram
  aspectHistogram: Histogram
  heatmap: { grid: number; all: number[]; byClass: Record<number, number[]> }
  scatter: { w: number; h: number; c: number }[]
  cooccurrence: { classIds: number[]; matrix: number[][] }
  issues: AnalysisIssue[]
}
export interface SplitComparison {
  classes: { id: number; name: string; trainShare: number; valShare: number; trainInstances: number; valInstances: number }[]
  classesMissingInVal: { id: number; name: string }[]
}
export interface Recommendation { level: 'info' | 'warning'; message: string }

/** Resolve a Dataset row to its train (required) and val (optional) COCO docs. */
export function loadCocoSplits(dataset: MergeRow, userRoot: string): { train: LoadedSplit; val: LoadedSplit | null } {
  const root = datasetRoot(userRoot, dataset)
  const load = (annoRel: string | null, imageRel: string | null, annoDefault: string, imageDefault: string): LoadedSplit | null => {
    const anno = annoRel || annoDefault
    const images = imageRel || imageDefault
    const annoPath = path.isAbsolute(anno) ? anno : path.join(root, anno)
    if (!fs.existsSync(annoPath)) return null
    const imageDir = path.isAbsolute(images) ? images : path.join(root, images)
    const doc = JSON.parse(fs.readFileSync(annoPath, 'utf-8')) as CocoDocEntry
    if (!Array.isArray(doc.images) || !Array.isArray(doc.annotations) || !Array.isArray(doc.categories)) {
      throw new Error(`Invalid COCO annotation file: ${annoPath}`)
    }
    return { doc, annoPath, imageDir }
  }
  const train = load(dataset.trainAnnoPath, dataset.trainImagePath, 'data/annotations/instance_train.json', 'data/train')
  if (!train) throw new Error('Train annotation file not found under the dataset directory.')
  const val = load(dataset.evalAnnoPath, dataset.evalImagePath, 'data/annotations/instance_val.json', 'data/val')
  return { train, val }
}

// Fixed bin edges (upper bound of each bucket; the label list is one longer).
const SIDE_BINS = { labels: ['<4', '4–8', '8–16', '16–32', '32–64', '64–128', '128–256', '256–512', '512+'], edges: [4, 8, 16, 32, 64, 128, 256, 512] }
const REL_BINS = { labels: ['<1%', '1–2%', '2–5%', '5–10%', '10–20%', '20–50%', '50%+'], edges: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5] }
const ASPECT_BINS = {
  labels: ['<1:8', '1:8–1:4', '1:4–1:2', '1:2–1:1.4', '~1:1', '1.4:1–2:1', '2:1–4:1', '4:1–8:1', '>8:1'],
  edges: [1 / 8, 1 / 4, 1 / 2, 1 / 1.4, 1.4, 2, 4, 8],
}
const PER_IMAGE_LABELS = ['0', '1', '2', '3', '4', '5–9', '10–19', '20+']
const SCATTER_MAX = 2000
const CLASS_SCATTER_MAX = 600
const SAMPLE_BOX_CAP = 50
const HEATMAP_GRID = 16

function bucketIndex(value: number, edges: number[]): number {
  for (let i = 0; i < edges.length; i++) if (value < edges[i]) return i
  return edges.length
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))))
  return sorted[idx]
}

function median(sorted: number[]): number {
  if (sorted.length === 0) return 0
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]); const y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]); const y2 = Math.min(a[1] + a[3], b[1] + b[3])
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  if (inter <= 0) return 0
  return inter / (a[2] * a[3] + b[2] * b[3] - inter)
}

export function analyzeCocoSplit(doc: CocoDocEntry, imageDir: string, annoPath = ''): SplitAnalysis {
  const imageById = new Map<number, CocoImageEntry>()
  const fileExists = new Map<number, boolean>()
  const issues = new Map<IssueKind, { count: number; examples: string[] }>()
  const addIssue = (kind: IssueKind, example?: string) => {
    const entry = issues.get(kind) ?? { count: 0, examples: [] }
    entry.count++
    if (example && entry.examples.length < 10 && !entry.examples.includes(example)) entry.examples.push(example)
    issues.set(kind, entry)
  }

  const perImageAnnCount = new Map<number, number>()
  const perImageClasses = new Map<number, Set<number>>()
  const sizeCount = new Map<string, number>()
  let numMissingSize = 0

  for (const image of doc.images ?? []) {
    imageById.set(image.id, image)
    if (image.width == null || image.height == null || !image.width || !image.height) numMissingSize++
    else {
      const key = `${image.width}x${image.height}`
      sizeCount.set(key, (sizeCount.get(key) ?? 0) + 1)
    }
  }

  const numImages = doc.images.length
  const categories = (doc.categories ?? []).map(c => ({ id: c.id, name: c.name }))
  const categoryIds = new Set(categories.map(c => c.id))
  const K = categories.length

  const sideByClass = new Map<number, number[]>()
  const relByClass = new Map<number, number[]>()
  const aspectByClass = new Map<number, number[]>()
  const edgeByClass = new Map<number, { touch: number; total: number }>()
  const bucketsByClass = new Map<number, { small: number; medium: number; large: number }>()
  const instancesByClass = new Map<number, number>()
  const imagesByClass = new Map<number, Set<number>>()

  const sideHistAll = new Array(SIDE_BINS.labels.length).fill(0)
  const relHistAll = new Array(REL_BINS.labels.length).fill(0)
  const aspectHistAll = new Array(ASPECT_BINS.labels.length).fill(0)
  const sideHistClass = new Map<number, number[]>()
  const relHistClass = new Map<number, number[]>()
  const aspectHistClass = new Map<number, number[]>()
  const heatAll = new Array(HEATMAP_GRID * HEATMAP_GRID).fill(0)
  const heatClass = new Map<number, number[]>()
  const scatterAll: { w: number; h: number; c: number }[] = []
  const scatterByClass = new Map<number, { w: number; h: number }[]>()
  const boxesByImage = new Map<number, { cls: number; box: [number, number, number, number] }[]>()
  const perImageClassCount = new Map<number, Map<number, number>>()
  const classImageSide = new Map<number, Map<number, { min: number; max: number }>>()
  const perClassIssues = new Map<number, Partial<Record<IssueKind, number>>>()
  const bumpClassIssue = (cls: number, kind: IssueKind) => {
    if (!categoryIds.has(cls)) return
    const m = perClassIssues.get(cls) ?? {}
    m[kind] = (m[kind] ?? 0) + 1
    perClassIssues.set(cls, m)
  }

  const bump = (map: Map<number, number[]>, cls: number, len: number, idx: number) => {
    const arr = map.get(cls) ?? new Array(len).fill(0)
    arr[idx]++
    map.set(cls, arr)
  }

  for (const image of doc.images) {
    const file = path.join(imageDir, image.file_name)
    fileExists.set(image.id, fs.existsSync(file))
    if (!fileExists.get(image.id)) addIssue('missing_file', image.file_name)
  }

  let validAnnotations = 0
  for (const ann of doc.annotations ?? []) {
    const image = imageById.get(ann.image_id)
    if (!image) { addIssue('orphan_annotation', String(ann.id ?? '')); continue }
    const cls = ann.category_id
    if (!categoryIds.has(cls)) addIssue('unknown_category', String(cls))
    const raw = Array.isArray(ann.bbox) ? ann.bbox as number[] : []
    const valid = raw.length === 4 && raw.every(v => typeof v === 'number' && Number.isFinite(v)) && raw[2] > 0 && raw[3] > 0
    if (!valid) { addIssue('invalid_bbox', image.file_name); bumpClassIssue(cls, 'invalid_bbox'); continue }
    const [x, y, w, h] = raw as [number, number, number, number]
    const W = image.width ?? 0
    const H = image.height ?? 0
    const sizeKnown = W > 0 && H > 0
    if (!sizeKnown) { addIssue('missing_image_size', image.file_name); bumpClassIssue(cls, 'missing_image_size') }

    perImageAnnCount.set(image.id, (perImageAnnCount.get(image.id) ?? 0) + 1)
    if (!perImageClasses.has(image.id)) perImageClasses.set(image.id, new Set())
    perImageClasses.get(image.id)!.add(cls)
    const pic = perImageClassCount.get(image.id) ?? new Map<number, number>()
    pic.set(cls, (pic.get(cls) ?? 0) + 1)
    perImageClassCount.set(image.id, pic)
    instancesByClass.set(cls, (instancesByClass.get(cls) ?? 0) + 1)
    if (!imagesByClass.has(cls)) imagesByClass.set(cls, new Set())
    imagesByClass.get(cls)!.add(image.id)
    if (!boxesByImage.has(image.id)) boxesByImage.set(image.id, [])
    boxesByImage.get(image.id)!.push({ cls, box: [x, y, w, h] })
    validAnnotations++

    if (w < 4 || h < 4) { addIssue('tiny_box', image.file_name); bumpClassIssue(cls, 'tiny_box') }
    if (sizeKnown && (x < -1 || y < -1 || x + w > W + 1 || y + h > H + 1)) { addIssue('out_of_bounds', image.file_name); bumpClassIssue(cls, 'out_of_bounds') }

    const side = Math.sqrt(w * h)
    const aspect = w / h
    const sideTrack = classImageSide.get(cls) ?? new Map<number, { min: number; max: number }>()
    const prevSide = sideTrack.get(image.id)
    sideTrack.set(image.id, prevSide ? { min: Math.min(prevSide.min, side), max: Math.max(prevSide.max, side) } : { min: side, max: side })
    classImageSide.set(cls, sideTrack)
    const arr = (m: Map<number, number[]>, v: number) => { const l = m.get(cls) ?? []; l.push(v); m.set(cls, l) }
    arr(sideByClass, side)
    arr(aspectByClass, aspect)
    // COCO size buckets by area: small < 32², medium < 96² (side is sqrt(area)).
    const bucket: 'small' | 'medium' | 'large' = side < 96 ? (side < 32 ? 'small' : 'medium') : 'large'
    const bb = bucketsByClass.get(cls) ?? { small: 0, medium: 0, large: 0 }
    bb[bucket]++
    bucketsByClass.set(cls, bb)

    bump(sideHistClass, cls, SIDE_BINS.labels.length, bucketIndex(side, SIDE_BINS.edges))
    sideHistAll[bucketIndex(side, SIDE_BINS.edges)]++
    bump(aspectHistClass, cls, ASPECT_BINS.labels.length, bucketIndex(aspect, ASPECT_BINS.edges))
    aspectHistAll[bucketIndex(aspect, ASPECT_BINS.edges)]++
    scatterAll.push({ w, h, c: cls })
    const scs = scatterByClass.get(cls) ?? []
    scs.push({ w, h })
    scatterByClass.set(cls, scs)

    if (sizeKnown) {
      const rel = Math.sqrt((w * h) / (W * H))
      arr(relByClass, rel)
      bump(relHistClass, cls, REL_BINS.labels.length, bucketIndex(rel, REL_BINS.edges))
      relHistAll[bucketIndex(rel, REL_BINS.edges)]++
      const cx = Math.min(0.9999, Math.max(0, (x + w / 2) / W))
      const cy = Math.min(0.9999, Math.max(0, (y + h / 2) / H))
      const cell = Math.floor(cy * HEATMAP_GRID) * HEATMAP_GRID + Math.floor(cx * HEATMAP_GRID)
      heatAll[cell]++
      bump(heatClass, cls, HEATMAP_GRID * HEATMAP_GRID, cell)
      const touch = x <= 1 || y <= 1 || x + w >= W - 1 || y + h >= H - 1
      const e = edgeByClass.get(cls) ?? { touch: 0, total: 0 }
      e.total++; if (touch) e.touch++
      edgeByClass.set(cls, e)
    }
  }

  // Duplicate boxes: same image + same class + IoU > 0.95. O(n²) per image is
  // fine — even dense defect images hold dozens, not thousands, of boxes.
  for (const [imageId, boxes] of boxesByImage) {
    const counted = new Set<number>()
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        if (boxes[i].cls !== boxes[j].cls || counted.has(j)) continue
        if (iou(boxes[i].box, boxes[j].box) > 0.95) {
          counted.add(j)
          addIssue('duplicate_box', imageById.get(imageId)?.file_name)
          bumpClassIssue(boxes[i].cls, 'duplicate_box')
        }
      }
    }
  }

  // Annotations-per-image histogram (background images included as bin "0").
  const perImageCounts = new Array(PER_IMAGE_LABELS.length).fill(0)
  let annSum = 0; let annMax = 0; let numBackground = 0
  for (const image of doc.images) {
    const n = perImageAnnCount.get(image.id) ?? 0
    if (n === 0) numBackground++
    annSum += n; annMax = Math.max(annMax, n)
    perImageCounts[n <= 4 ? n : n < 10 ? 5 : n < 20 ? 6 : 7]++
  }

  const totalInstances = validAnnotations
  const classes: ClassStat[] = categories.map(c => {
    const sides = (sideByClass.get(c.id) ?? []).sort((a, b) => a - b)
    const rels = (relByClass.get(c.id) ?? []).sort((a, b) => a - b)
    const aspects = (aspectByClass.get(c.id) ?? []).sort((a, b) => a - b)
    const instances = instancesByClass.get(c.id) ?? 0
    if (instances === 0) addIssue('empty_class', c.name)
    const edge = edgeByClass.get(c.id)
    return {
      id: c.id, name: c.name, instances,
      images: imagesByClass.get(c.id)?.size ?? 0,
      share: totalInstances > 0 ? instances / totalInstances : 0,
      side: {
        min: sides[0] ?? 0, p10: percentile(sides, 10), median: median(sides),
        mean: sides.length ? sides.reduce((a, b) => a + b, 0) / sides.length : 0,
        p90: percentile(sides, 90), max: sides[sides.length - 1] ?? 0,
      },
      relSideMedian: median(rels),
      aspectMedian: median(aspects),
      edgeTouchRate: edge && edge.total > 0 ? edge.touch / edge.total : 0,
      sizeBuckets: bucketsByClass.get(c.id) ?? { small: 0, medium: 0, large: 0 },
    }
  })

  // Balance metrics over the per-class instance shares.
  const counts = classes.map(c => c.instances)
  const positive = counts.filter(n => n > 0)
  const hasZero = counts.some(n => n === 0)
  const imbalanceRatio = hasZero || positive.length === 0
    ? null
    : Math.max(...positive) / Math.min(...positive)
  let entropy = 0
  for (const n of counts) {
    const p = totalInstances > 0 ? n / totalInstances : 0
    if (p > 0) entropy -= p * Math.log(p)
  }
  const normalizedEntropy = K > 1 ? entropy / Math.log(K) : 1
  const sorted = [...counts].sort((a, b) => a - b)
  let gini = 0
  if (totalInstances > 0 && K > 0) {
    let weighted = 0
    sorted.forEach((n, i) => { weighted += (i + 1) * n })
    gini = (2 * weighted) / (K * totalInstances) - (K + 1) / K
  }

  // Class co-occurrence: number of images containing both classes.
  const presentIds = classes.map(c => c.id)
  const matrix = presentIds.map(() => presentIds.map(() => 0))
  const idxOf = new Map(presentIds.map((id, i) => [id, i]))
  for (const set of perImageClasses.values()) {
    const ids = [...set].filter(id => idxOf.has(id)).map(id => idxOf.get(id)!)
    for (const a of ids) for (const b of ids) matrix[a][b]++
  }

  // Scatter points: deterministic stride sampling keeps ≤2000 without RNG.
  const stride = Math.max(1, Math.ceil(scatterAll.length / SCATTER_MAX))
  const scatter = scatterAll.filter((_, i) => i % stride === 0).slice(0, SCATTER_MAX)

  const imageSizes = [...sizeCount.entries()]
    .map(([key, count]) => {
      const [w, h] = key.split('x').map(Number)
      return { width: w, height: h, count }
    })
    .sort((a, b) => b.count - a.count)
    .slice(0, 20)

  // Per-class drill-down: one entry for every declared category.
  const classDetails: Record<number, ClassDetail> = {}
  for (const c of categories) {
    const imgSet = imagesByClass.get(c.id)
    const orderedIds = imgSet ? doc.images.filter(im => imgSet.has(im.id)).map(im => im.id) : []

    const hist = new Array(PER_IMAGE_LABELS.length).fill(0)
    let instSum = 0; let instMax = 0; let solo = 0
    for (const id of orderedIds) {
      const n = perImageClassCount.get(id)?.get(c.id) ?? 0
      hist[n <= 4 ? n : n < 10 ? 5 : n < 20 ? 6 : 7]++
      instSum += n; instMax = Math.max(instMax, n)
      if ((perImageClasses.get(id)?.size ?? 0) === 1) solo++
    }

    const clsScatterAll = scatterByClass.get(c.id) ?? []
    const clsStride = Math.max(1, Math.ceil(clsScatterAll.length / CLASS_SCATTER_MAX))
    const clsScatter = clsScatterAll.filter((_, i) => i % clsStride === 0).slice(0, CLASS_SCATTER_MAX)

    const clsSizeCount = new Map<string, number>()
    for (const id of orderedIds) {
      const im = imageById.get(id)!
      if (im.width && im.height) {
        const key = `${im.width}x${im.height}`
        clsSizeCount.set(key, (clsSizeCount.get(key) ?? 0) + 1)
      }
    }
    const clsImageSizes = [...clsSizeCount.entries()]
      .map(([key, count]) => {
        const [w, h] = key.split('x').map(Number)
        return { width: w, height: h, count }
      })
      .sort((a, b) => b.count - a.count)
      .slice(0, 10)

    const clsIssues: Partial<Record<IssueKind, number>> = { ...(perClassIssues.get(c.id) ?? {}) }
    const missingFiles = orderedIds.filter(id => !fileExists.get(id)).length
    if (missingFiles > 0) clsIssues.missing_file = missingFiles

    // Sample images: smallest/largest instances first, then a deterministic
    // stride over the class's image list, skipping missing files and anything
    // already picked.
    const sideOf = classImageSide.get(c.id) ?? new Map<number, { min: number; max: number }>()
    const present = orderedIds.filter(id => fileExists.get(id))
    const picked = new Set<number>()
    const makeSample = (id: number, kind: ClassSampleImage['kind']): ClassSampleImage => {
      const im = imageById.get(id)!
      const all = boxesByImage.get(id) ?? []
      return {
        kind, fileName: im.file_name, path: path.join(imageDir, im.file_name),
        width: im.width ?? 0, height: im.height ?? 0,
        boxes: all.filter(b => b.cls === c.id).slice(0, SAMPLE_BOX_CAP).map(b => b.box),
        otherBoxes: all.filter(b => b.cls !== c.id).slice(0, SAMPLE_BOX_CAP).map(b => b.box),
      }
    }
    const samples: ClassSampleImage[] = []
    for (const id of [...present].sort((a, b) => (sideOf.get(a)?.min ?? 0) - (sideOf.get(b)?.min ?? 0)).slice(0, 4)) {
      picked.add(id); samples.push(makeSample(id, 'smallest'))
    }
    for (const id of present.filter(i => !picked.has(i)).sort((a, b) => (sideOf.get(b)?.max ?? 0) - (sideOf.get(a)?.max ?? 0)).slice(0, 4)) {
      picked.add(id); samples.push(makeSample(id, 'largest'))
    }
    const sampleStride = Math.max(1, Math.ceil(orderedIds.length / 8))
    let sampled = 0
    for (let i = 0; i < orderedIds.length && sampled < 8; i += sampleStride) {
      const id = orderedIds[i]
      if (picked.has(id) || !fileExists.get(id)) continue
      picked.add(id); samples.push(makeSample(id, 'sample')); sampled++
    }

    classDetails[c.id] = {
      perImageHistogram: hist,
      perImageMean: orderedIds.length ? instSum / orderedIds.length : 0,
      perImageMax: instMax,
      soloImages: solo,
      scatter: clsScatter,
      imageSizes: clsImageSizes,
      issues: clsIssues,
      samples,
    }
  }

  return {
    annoPath, imageDir,
    numImages, numAnnotations: validAnnotations, numBackgroundImages: numBackground,
    annotationsPerImage: { labels: PER_IMAGE_LABELS, counts: perImageCounts, mean: numImages ? annSum / numImages : 0, max: annMax },
    imageSizes, classes, classDetails,
    balance: { imbalanceRatio, normalizedEntropy, giniCoefficient: gini },
    sideHistogram: { labels: SIDE_BINS.labels, all: sideHistAll, byClass: Object.fromEntries(sideHistClass) },
    relativeSideHistogram: { labels: REL_BINS.labels, all: relHistAll, byClass: Object.fromEntries(relHistClass) },
    aspectHistogram: { labels: ASPECT_BINS.labels, all: aspectHistAll, byClass: Object.fromEntries(aspectHistClass) },
    heatmap: { grid: HEATMAP_GRID, all: heatAll, byClass: Object.fromEntries(heatClass) },
    scatter,
    cooccurrence: { classIds: presentIds, matrix },
    issues: [...issues.entries()].map(([kind, v]) => ({ kind, count: v.count, examples: v.examples })),
  }
}

export function compareSplits(train: SplitAnalysis, val: SplitAnalysis | null): SplitComparison {
  const valById = new Map((val?.classes ?? []).map(c => [c.id, c]))
  const classes = train.classes.map(c => {
    const v = valById.get(c.id)
    return { id: c.id, name: c.name, trainShare: c.share, valShare: v?.share ?? 0, trainInstances: c.instances, valInstances: v?.instances ?? 0 }
  })
  return {
    classes,
    classesMissingInVal: val ? classes.filter(c => c.valInstances === 0).map(c => ({ id: c.id, name: c.name })) : [],
  }
}

export function buildRecommendations(train: SplitAnalysis, val: SplitAnalysis | null, comparison: SplitComparison): Recommendation[] {
  const out: Recommendation[] = []
  const K = train.classes.length
  const total = train.numAnnotations

  if (train.balance.imbalanceRatio != null && train.balance.imbalanceRatio > 10) {
    const sorted = [...train.classes].filter(c => c.instances > 0).sort((a, b) => b.instances - a.instances)
    const max = sorted[0]; const min = sorted[sorted.length - 1]
    const under = train.classes.filter(c => c.instances > 0 && c.share < 1 / (2 * K)).map(c => c.name)
    out.push({
      level: 'warning',
      message: `Strong class imbalance (ratio ${train.balance.imbalanceRatio.toFixed(1)}: "${max.name}" vs "${min.name}").` +
        (under.length ? ` Consider oversampling or copy-paste augmentation for: ${under.join(', ')}.` : ''),
    })
  }
  const rare = train.classes.filter(c => c.instances > 0 && c.instances < 50).map(c => `${c.name} (${c.instances})`)
  if (rare.length) out.push({ level: 'warning', message: `Classes with fewer than 50 train instances — likely too rare to learn: ${rare.join(', ')}.` })

  if (val) {
    const missing = comparison.classesMissingInVal.map(c => c.name)
    if (missing.length) out.push({ level: 'warning', message: `Classes with zero val instances — their validation mAP is meaningless: ${missing.join(', ')}.` })
    const shifted = comparison.classes.filter(c =>
      c.trainInstances >= 20 && c.valInstances >= 20 &&
      c.trainShare > 0 && (c.valShare > 2 * c.trainShare || c.trainShare > 2 * c.valShare))
    if (shifted.length) out.push({ level: 'warning', message: `Class distribution differs between train and val by more than 2×: ${shifted.map(c => `${c.name} (train ${(c.trainShare * 100).toFixed(1)}% / val ${(c.valShare * 100).toFixed(1)}%)`).join(', ')}.` })
  } else {
    out.push({ level: 'info', message: 'No validation split found — hold out val images so metrics are measurable.' })
  }

  const smallShare = total > 0 ? train.classes.reduce((a, c) => a + c.sizeBuckets.small, 0) / total : 0
  if (smallShare > 0.4) out.push({ level: 'warning', message: `${(smallShare * 100).toFixed(0)}% of instances are small objects (<32px side). Consider a larger input size, tiling/cropping, or higher-resolution imaging.` })

  const bgShare = train.numImages > 0 ? train.numBackgroundImages / train.numImages : 0
  if (bgShare > 0.5) out.push({ level: 'warning', message: `${(bgShare * 100).toFixed(0)}% of train images contain no annotations. Too many background images can bias the model towards false negatives — consider trimming them.` })
  else if (train.numImages > 0 && train.numBackgroundImages === 0) out.push({ level: 'info', message: 'No background (annotation-free) images in the train split. A few hard negatives usually reduce false positives.' })

  const issueMessages: Record<IssueKind, string> = {
    missing_file: 'image files listed in the annotation JSON are missing on disk',
    invalid_bbox: 'annotations have an invalid bounding box (non-finite values or non-positive size)',
    out_of_bounds: 'bounding boxes extend beyond the image bounds',
    tiny_box: 'bounding boxes are smaller than 4px on one side',
    duplicate_box: 'near-duplicate annotations (IoU > 0.95, same image and class)',
    unknown_category: 'annotations reference a category id not present in the categories list',
    empty_class: 'declared categories have zero instances',
    missing_image_size: 'image entries lack width/height — relative size metrics skip them',
    orphan_annotation: 'annotations reference an image id not present in the images list',
  }
  for (const issue of train.issues) {
    out.push({ level: 'warning', message: `Data issue: ${issue.count}× ${issueMessages[issue.kind]}${issue.examples.length ? ` (e.g. ${issue.examples.slice(0, 3).join(', ')})` : ''}.` })
  }
  return out
}
