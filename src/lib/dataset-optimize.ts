/**
 * Dataset optimization → a NEW COCO dataset (the source is never touched).
 *
 * `planOptimization` is pure and deterministic — the same options+seed always
 * yields the identical plan, so the Preview the user confirms is exactly what
 * Create executes. `executeOptimization` stages files then renames, mirroring
 * `executeDatasetMerge`, and writes `optimize-report.json`.
 *
 * Methods, in order: (a) drop the images marked in the Similarity tab,
 * (b) undersample majority classes, (c) oversample minority classes with
 * geometric/photometric transforms, (d) defect copy-paste. The val split is
 * never augmented or undersampled — it only loses explicitly marked images.
 */
import fs from 'fs'
import fsp from 'fs/promises'
import path from 'path'
import { createHash } from 'crypto'
import sharp, { type Sharp } from 'sharp'
import { z } from 'zod'
import { cocoClassStats } from './dataset-merge'
import { generateDatasetYaml } from './dataset-yaml'
import type { LoadedSplit, CocoDocEntry } from './dataset-analysis'

/* ------------------------------ options ------------------------------ */

export const TRANSFORMS = ['hflip', 'vflip', 'rot90', 'rot180', 'rot270', 'brightness', 'contrast', 'noise', 'blur'] as const
export type Transform = (typeof TRANSFORMS)[number]
const GEOMETRIC: Transform[] = ['hflip', 'vflip', 'rot90', 'rot180', 'rot270']
const PHOTOMETRIC: Transform[] = ['brightness', 'contrast', 'noise', 'blur']

export const optimizeOptionsSchema = z.object({
  removeKeys: z.array(z.string()).default([]),
  undersample: z.object({
    enabled: z.boolean(),
    maxInstancesPerClass: z.number().int().min(1),
    maxBackgroundImages: z.number().int().min(0).nullable(),
  }),
  oversample: z.object({
    enabled: z.boolean(),
    targetInstancesPerClass: z.number().int().min(1),
    classIds: z.array(z.number().int()),           // [] = every class below target
    maxCopiesPerImage: z.number().int().min(1).max(10),
    transforms: z.array(z.enum(TRANSFORMS)),
  }),
  copyPaste: z.object({
    enabled: z.boolean(),
    classIds: z.array(z.number().int()),
    targetInstancesPerClass: z.number().int().min(1),
    maxPastesPerImage: z.number().int().min(1).max(5),
    placement: z.enum(['original', 'random']),
    jitter: z.number().min(0).max(0.5),
    feather: z.number().min(0).max(0.5),
    scaleRange: z.tuple([z.number().min(0.5).max(2), z.number().min(0.5).max(2)]),
    hflipProb: z.number().min(0).max(1),
    destination: z.enum(['background', 'any']),
    contextPad: z.number().int().min(0).max(32),
    matchBrightness: z.boolean(),
  }),
  seed: z.number().int(),
})
export type OptimizeOptions = z.infer<typeof optimizeOptionsSchema>

/* ------------------------------ plan ------------------------------ */

export interface GeoOp { op: 'hflip' | 'vflip' | 'rot90' | 'rot180' | 'rot270' }
export interface PhotoOp { op: 'brightness' | 'contrast' | 'noise' | 'blur'; value: number }
export type SynthOp = GeoOp | PhotoOp

export interface SynthEntry {
  kind: 'oversample' | 'copypaste'
  /** oversample: the image being augmented; copypaste: the destination image. */
  sourceImageId: number
  fileName: string            // data/train-relative output name
  ops?: SynthOp[]             // oversample
  pastes?: PasteOp[]          // copypaste
  newAnnotations: OutAnn[]
}
export interface PasteOp {
  sourceImageId: number
  bbox: [number, number, number, number] // source px
  scale: number; hflip: boolean
  box: [number, number, number, number]  // placed box in dest px
}
interface OutAnn {
  category_id: number
  bbox: [number, number, number, number]
  segmentation?: unknown
  area?: number
}
export interface ClassSummary { id: number; name: string; before: { instances: number; images: number }; after: { instances: number; images: number } }
export interface OptimizePlan {
  keptTrainIds: number[]; keptValIds: number[]
  synthetic: SynthEntry[]
  removed: { key: string; reason: 'similarity' | 'undersample' | 'background' }[]
  summary: { train: ClassSummary[]; val: ClassSummary[] }
  totals: { trainImagesBefore: number; trainImagesAfter: number; valImagesBefore: number; valImagesAfter: number; syntheticImages: number }
  warnings: string[]
  options: OptimizeOptions
}

/** mulberry32 — small deterministic PRNG so preview == create. */
export function mulberrySeedOf(seed: number): () => number {
  return mulberry32(seed)
}
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

interface ImgWork {
  id: number; file_name: string; W: number; H: number; split: 'train' | 'val'
  anns: { category_id: number; bbox: [number, number, number, number]; segmentation?: unknown; area?: number; rleDropped?: boolean }[]
}

function validBbox(b: unknown): b is [number, number, number, number] {
  return Array.isArray(b) && b.length === 4 && b.every(v => typeof v === 'number' && Number.isFinite(v)) && (b as number[])[2] > 0 && (b as number[])[3] > 0
}

function polyArea(seg: unknown): number | null {
  if (!Array.isArray(seg) || seg.length === 0) return null
  const poly = Array.isArray(seg[0]) ? seg[0] as number[] : seg as number[]
  if (!Array.isArray(poly) || poly.length < 6) return null
  let area = 0
  for (let i = 0; i < poly.length; i += 2) {
    const j = (i + 2) % poly.length
    area += poly[i] * poly[j + 1] - poly[j] * poly[i + 1]
  }
  return Math.abs(area) / 2
}

/* ------------------ geometric transforms (bbox + polygon) ------------------
 * sharp.rotate(90) is CLOCKWISE. rot90 cw: (x,y)→(H−y, x) over new W'=H.
 * rot270 (= ccw 90): (x,y)→(y, W−x), new W'=H. */

function transformPoint(x: number, y: number, op: GeoOp['op'], W: number, H: number): [number, number] {
  switch (op) {
    case 'hflip': return [W - x, y]
    case 'vflip': return [x, H - y]
    case 'rot180': return [W - x, H - y]
    case 'rot90': return [H - y, x]
    case 'rot270': return [y, W - x]
  }
}

export function transformBbox(bbox: [number, number, number, number], op: GeoOp['op'], W: number, H: number): [number, number, number, number] {
  const [x, y, w, h] = bbox
  switch (op) {
    case 'hflip': return [W - x - w, y, w, h]
    case 'vflip': return [x, H - y - h, w, h]
    case 'rot180': return [W - x - w, H - y - h, w, h]
    case 'rot90': return [H - y - h, x, h, w]
    case 'rot270': return [y, W - x - w, h, w]
  }
}

export function rotatedSize(op: GeoOp['op'], W: number, H: number): [number, number] {
  return op === 'rot90' || op === 'rot270' ? [H, W] : [W, H]
}

function transformSegmentation(seg: unknown, op: GeoOp['op'], W: number, H: number): unknown {
  if (!Array.isArray(seg)) return undefined   // RLE dropped by caller
  return seg.map(poly => {
    if (!Array.isArray(poly)) return poly
    const out: number[] = []
    for (let i = 0; i < poly.length; i += 2) {
      const [nx, ny] = transformPoint(poly[i], poly[i + 1], op, W, H)
      out.push(nx, ny)
    }
    return out
  })
}

function annArea(bbox: [number, number, number, number], seg: unknown): number {
  return polyArea(seg) ?? bbox[2] * bbox[3]
}

/* ------------------------------ planning ------------------------------ */

export function planOptimization(train: CocoDocEntry, val: CocoDocEntry | null, options: OptimizeOptions): OptimizePlan {
  const warnings: string[] = []
  const rand = mulberry32(options.seed)
  const catName = new Map(train.categories.map(c => [c.id, c.name]))

  const toWork = (doc: CocoDocEntry, split: 'train' | 'val'): ImgWork[] => {
    const annsByImage = new Map<number, ImgWork['anns']>()
    let rleDropped = 0
    for (const ann of doc.annotations) {
      if (!validBbox(ann.bbox)) continue
      const entry: ImgWork['anns'][number] = {
        category_id: ann.category_id,
        bbox: [...ann.bbox] as [number, number, number, number],
        segmentation: ann.segmentation,
        area: ann.area,
      }
      if (entry.segmentation != null && !Array.isArray(entry.segmentation)) {
        entry.segmentation = undefined
        entry.rleDropped = true
        rleDropped++
      }
      const list = annsByImage.get(ann.image_id) ?? []
      list.push(entry)
      annsByImage.set(ann.image_id, list)
    }
    if (rleDropped) warnings.push(`${rleDropped} RLE segmentation(s) were dropped (no polygon data).`)
    return doc.images.map(im => ({
      id: im.id, file_name: im.file_name, W: im.width ?? 0, H: im.height ?? 0, split,
      anns: annsByImage.get(im.id) ?? [],
    }))
  }

  const trainImgs = toWork(train, 'train')
  const valImgs = val ? toWork(val, 'val') : []

  const perClassCounts = (imgs: ImgWork[]) => {
    const instances = new Map<number, number>()
    const images = new Map<number, Set<number>>()
    for (const im of imgs) for (const a of im.anns) {
      instances.set(a.category_id, (instances.get(a.category_id) ?? 0) + 1)
      if (!images.has(a.category_id)) images.set(a.category_id, new Set())
      images.get(a.category_id)!.add(im.id)
    }
    return { instances, images }
  }
  const beforeTrain = perClassCounts(trainImgs)
  const beforeVal = perClassCounts(valImgs)

  /* 1. remove marked keys */
  const removeSet = new Set(options.removeKeys)
  const removed: OptimizePlan['removed'] = []
  const keptTrain = trainImgs.filter(im => {
    if (removeSet.has(`train/${im.file_name}`)) { removed.push({ key: `train/${im.file_name}`, reason: 'similarity' }); return false }
    return true
  })
  const keptVal = valImgs.filter(im => {
    if (removeSet.has(`val/${im.file_name}`)) { removed.push({ key: `val/${im.file_name}`, reason: 'similarity' }); return false }
    return true
  })

  /* 2. undersample (train only) */
  const current = perClassCounts(keptTrain)
  const keep = new Set(keptTrain.map(im => im.id))
  if (options.undersample.enabled) {
    const cap = options.undersample.maxInstancesPerClass
    const order = [...keptTrain].sort(() => rand() - 0.5)   // seeded shuffle
    for (const im of order) {
      if (!keep.has(im.id)) continue
      if (im.anns.length === 0) continue
      const over = [...current.instances.entries()].filter(([, n]) => n > cap).map(([c]) => c)
      if (over.length === 0) break
      // never drop an image containing a class at/below the cap
      if (im.anns.every(a => (current.instances.get(a.category_id) ?? 0) > cap)) {
        keep.delete(im.id)
        for (const a of im.anns) current.instances.set(a.category_id, (current.instances.get(a.category_id) ?? 0) - 1)
        removed.push({ key: `train/${im.file_name}`, reason: 'undersample' })
      }
    }
    if (options.undersample.maxBackgroundImages != null) {
      const bg = keptTrain.filter(im => keep.has(im.id) && im.anns.length === 0)
      const excess = bg.length - options.undersample.maxBackgroundImages
      if (excess > 0) {
        const shuffled = [...bg].sort(() => rand() - 0.5).slice(0, excess)
        for (const im of shuffled) { keep.delete(im.id); removed.push({ key: `train/${im.file_name}`, reason: 'background' }) }
      }
    }
  }
  const finalTrain = keptTrain.filter(im => keep.has(im.id))

  /* 3. oversample (train only) */
  const synthetic: SynthEntry[] = []
  const counts = perClassCounts(finalTrain)
  const synthSeq = new Map<number, number>()
  const synthName = (im: ImgWork, tag: string) => {
    const ext = path.extname(im.file_name)
    const base = im.file_name.slice(0, im.file_name.length - ext.length)
    const n = (synthSeq.get(im.id) ?? 0) + 1
    synthSeq.set(im.id, n)
    return `${base}__${tag}${n}${ext}`
  }
  const geoSet = options.oversample.transforms.filter(t => GEOMETRIC.includes(t))
  const photoSet = options.oversample.transforms.filter(t => PHOTOMETRIC.includes(t))
  if (options.oversample.enabled && options.oversample.transforms.length > 0) {
    const targets = new Set(options.oversample.classIds.length ? options.oversample.classIds : train.categories.map(c => c.id))
    const classes = [...counts.instances.entries()]
      .filter(([c, n]) => targets.has(c) && n < options.oversample.targetInstancesPerClass)
      .sort((a, b) => a[1] - b[1])
    const copiesUsed = new Map<number, number>()
    const grown = new Map<number, number>()
    for (const [cls] of classes) {
      const candidates = finalTrain.filter(im => im.anns.some(a => a.category_id === cls))
      if (!candidates.length) continue
      let cursor = 0
      while ((counts.instances.get(cls) ?? 0) < options.oversample.targetInstancesPerClass) {
        // round-robin candidates that still have copy budget
        let picked: ImgWork | null = null
        for (let probe = 0; probe < candidates.length; probe++) {
          const c = candidates[(cursor + probe) % candidates.length]
          if ((copiesUsed.get(c.id) ?? 0) < options.oversample.maxCopiesPerImage) { picked = c; cursor = (cursor + probe + 1) % candidates.length; break }
        }
        if (!picked) break
        copiesUsed.set(picked.id, (copiesUsed.get(picked.id) ?? 0) + 1)

        const ops: SynthOp[] = []
        const geo = geoSet.length ? geoSet[Math.floor(rand() * geoSet.length)] : null
        if (geo) ops.push({ op: geo } as GeoOp)
        if (photoSet.length && rand() < 0.5) {
          const p = photoSet[Math.floor(rand() * photoSet.length)]
          if (p === 'brightness' || p === 'contrast') ops.push({ op: p, value: 0.8 + rand() * 0.4 })
          else if (p === 'noise') ops.push({ op: 'noise', value: 3 + rand() * 7 })
          else ops.push({ op: 'blur', value: 0.5 + rand() * 0.7 })
        }
        if (!ops.length) ops.push(geoSet.length ? { op: geoSet[0] as GeoOp['op'] } : { op: 'brightness', value: 1.05 })

        const geoOp = ops.find((o): o is GeoOp => 'op' in o && GEOMETRIC.includes(o.op as Transform))?.op
        const [W2, H2] = geoOp ? rotatedSize(geoOp, picked.W || 1, picked.H || 1) : [picked.W, picked.H]
        const newAnnotations: OutAnn[] = picked.anns.map(a => {
          const bbox = geoOp ? transformBbox(a.bbox, geoOp, picked.W, picked.H) : a.bbox
          const seg = geoOp && a.segmentation ? transformSegmentation(a.segmentation, geoOp, picked.W, picked.H) : a.segmentation
          return { category_id: a.category_id, bbox, segmentation: seg, area: annArea(bbox, seg) }
        })
        for (const a of newAnnotations) {
          counts.instances.set(a.category_id, (counts.instances.get(a.category_id) ?? 0) + 1)
          if (a.category_id !== cls) grown.set(a.category_id, (grown.get(a.category_id) ?? 0) + 1)
        }
        synthetic.push({ kind: 'oversample', sourceImageId: picked.id, fileName: synthName(picked, 'aug'), ops, newAnnotations })
      }
    }
    for (const [cls, extra] of grown) {
      const before = beforeTrain.instances.get(cls) ?? 0
      if (before > 0 && extra > before * 0.5) {
        warnings.push(`Oversampling grew non-target class "${catName.get(cls) ?? cls}" by ${extra} instances (>50% of its original ${before}).`)
      }
    }
  }

  /* 4. copy-paste (train only) */
  if (options.copyPaste.enabled) {
    const cp = options.copyPaste
    const targets = new Set(cp.classIds.length ? cp.classIds : train.categories.map(c => c.id))
    let bgDest = finalTrain.filter(im => im.anns.length === 0)
    const fewest = [...finalTrain].sort((a, b) => a.anns.length - b.anns.length)
    if (cp.destination === 'background' && bgDest.length === 0) {
      warnings.push('copy-paste destination=background but no background images remain — falling back to the least-annotated images.')
      bgDest = fewest.slice(0, Math.max(1, Math.floor(finalTrain.length * 0.05)))
    }
    const destinations = cp.destination === 'background' ? bgDest : finalTrain
    const sourcesByClass = new Map<number, { im: ImgWork; ann: ImgWork['anns'][number] }[]>()
    for (const im of finalTrain) for (const a of im.anns) {
      const list = sourcesByClass.get(a.category_id) ?? []
      list.push({ im, ann: a })
      sourcesByClass.set(a.category_id, list)
    }
    for (const cls of [...counts.instances.keys()].filter(c => targets.has(c)).sort((a, b) => (counts.instances.get(a) ?? 0) - (counts.instances.get(b) ?? 0))) {
      const sources = sourcesByClass.get(cls) ?? []
      if (!sources.length || (counts.instances.get(cls) ?? 0) >= cp.targetInstancesPerClass) continue
      let attempts = 0
      const maxAttempts = 3 * cp.targetInstancesPerClass
      while ((counts.instances.get(cls) ?? 0) < cp.targetInstancesPerClass && attempts++ < maxAttempts) {
        const dest = destinations[Math.floor(rand() * destinations.length)]
        if (!dest || !dest.W || !dest.H) { attempts--; if (destinations.every(d => !d.W || !d.H)) break; continue }
        const placed: [number, number, number, number][] = []
        const pastes: PasteOp[] = []
        const newAnns: OutAnn[] = []
        for (let k = 0; k < cp.maxPastesPerImage && (counts.instances.get(cls) ?? 0) + pastes.length < cp.targetInstancesPerClass; k++) {
          let ok = false
          for (let tries = 0; tries < 30 && !ok; tries++) {
            const src = sources[Math.floor(rand() * sources.length)]
            const scale = cp.scaleRange[0] + rand() * (cp.scaleRange[1] - cp.scaleRange[0])
            const flip = rand() < cp.hflipProb
            const sw = Math.max(1, Math.round(src.ann.bbox[2] * scale))
            const sh = Math.max(1, Math.round(src.ann.bbox[3] * scale))
            let cx: number; let cy: number
            if (cp.placement === 'original' && src.im.W && src.im.H) {
              cx = (src.ann.bbox[0] + src.ann.bbox[2] / 2) / src.im.W * dest.W + (rand() * 2 - 1) * cp.jitter * dest.W
              cy = (src.ann.bbox[1] + src.ann.bbox[3] / 2) / src.im.H * dest.H + (rand() * 2 - 1) * cp.jitter * dest.H
            } else {
              cx = sw / 2 + rand() * (dest.W - sw)
              cy = sh / 2 + rand() * (dest.H - sh)
            }
            const bx = Math.round(cx - sw / 2); const by = Math.round(cy - sh / 2)
            const box: [number, number, number, number] = [bx, by, sw, sh]
            if (bx < 0 || by < 0 || bx + sw > dest.W || by + sh > dest.H) continue
            const clash = (b: [number, number, number, number]) =>
              !(box[0] + box[2] + 2 <= b[0] || b[0] + b[2] + 2 <= box[0] || box[1] + box[3] + 2 <= b[1] || b[1] + b[3] + 2 <= box[1])
            if (dest.anns.some(a => clash(a.bbox)) || placed.some(clash)) continue
            placed.push(box)
            pastes.push({ sourceImageId: src.im.id, bbox: [...src.ann.bbox], scale, hflip: flip, box })
            newAnns.push({ category_id: cls, bbox: box, area: box[2] * box[3] })
            ok = true
          }
        }
        if (!pastes.length) continue
        // A copy-paste image keeps the destination's own annotations.
        const allAnns = [...dest.anns.map(a => ({ category_id: a.category_id, bbox: [...a.bbox] as [number, number, number, number], segmentation: a.segmentation, area: a.area })), ...newAnns]
        synthetic.push({ kind: 'copypaste', sourceImageId: dest.id, fileName: synthName(dest, 'cp'), pastes, newAnnotations: allAnns })
        counts.instances.set(cls, (counts.instances.get(cls) ?? 0) + pastes.length)
      }
      if ((counts.instances.get(cls) ?? 0) < cp.targetInstancesPerClass) {
        warnings.push(`copy-paste for "${catName.get(cls) ?? cls}" stopped at ${counts.instances.get(cls)} instances (attempt limit); sources or space ran out.`)
      }
    }
  }

  /* summary */
  const afterTrain = perClassCounts([
    ...finalTrain,
    ...synthetic.map(s => ({ id: s.sourceImageId, file_name: s.fileName, W: 0, H: 0, split: 'train' as const, anns: s.newAnnotations.map(a => ({ category_id: a.category_id, bbox: a.bbox, segmentation: a.segmentation, area: a.area })) })),
  ])
  const afterVal = perClassCounts(keptVal)
  const summaryOf = (before: ReturnType<typeof perClassCounts>, after: ReturnType<typeof perClassCounts>, cats: { id: number; name: string }[]): ClassSummary[] =>
    cats.map(c => ({
      id: c.id, name: c.name,
      before: { instances: before.instances.get(c.id) ?? 0, images: before.images.get(c.id)?.size ?? 0 },
      after: { instances: after.instances.get(c.id) ?? 0, images: after.images.get(c.id)?.size ?? 0 },
    }))

  return {
    keptTrainIds: finalTrain.map(im => im.id),
    keptValIds: keptVal.map(im => im.id),
    synthetic, removed,
    summary: {
      train: summaryOf(beforeTrain, afterTrain, train.categories),
      val: summaryOf(beforeVal, afterVal, val?.categories ?? train.categories),
    },
    totals: {
      trainImagesBefore: trainImgs.length, trainImagesAfter: finalTrain.length + synthetic.length,
      valImagesBefore: valImgs.length, valImagesAfter: keptVal.length,
      syntheticImages: synthetic.length,
    },
    warnings,
    options,
  }
}

/* ------------------------------ execution ------------------------------ */

export interface OptimizeExecuteOpts {
  plan: OptimizePlan
  splits: { train: LoadedSplit; val: LoadedSplit | null }
  targetDir: string
  onProgress?: (done: number, total: number) => void
}

const gaussian = (rand: () => number) => {
  const u = Math.max(rand(), 1e-9); const v = Math.max(rand(), 1e-9)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

/** Apply the planned ops; returns the image as a sharp pipeline (encoders may
 * be applied by the caller — raw pipelines encode fine). */
async function applyOps(file: string, ops: SynthOp[], rand: () => number): Promise<Sharp> {
  let img = sharp(file, { failOn: 'none' })
  for (const op of ops) {
    if (op.op === 'hflip') img = img.flop()
    else if (op.op === 'vflip') img = img.flip()
    else if (op.op === 'rot90') img = img.rotate(90)
    else if (op.op === 'rot180') img = img.rotate(180)
    else if (op.op === 'rot270') img = img.rotate(270)
    else if (op.op === 'blur') img = img.blur(op.value)
    else if (op.op === 'brightness') img = img.modulate({ brightness: op.value })
  }
  // Contrast and noise work on the raw pixels.
  const photo = ops.filter((o): o is PhotoOp => 'value' in o && (o.op === 'contrast' || o.op === 'noise'))
  if (photo.length) {
    const { data, info } = await img.raw().toBuffer({ resolveWithObject: true })
    const buf = Buffer.from(data)
    for (const op of photo) {
      if (op.op === 'contrast') {
        let mean = 0
        for (let i = 0; i < buf.length; i++) mean += buf[i]
        mean /= buf.length || 1
        for (let i = 0; i < buf.length; i++) buf[i] = Math.max(0, Math.min(255, Math.round(mean + (buf[i] - mean) * op.value)))
      } else {
        for (let i = 0; i < buf.length; i++) buf[i] = Math.max(0, Math.min(255, Math.round(buf[i] + gaussian(rand) * op.value)))
      }
    }
    img = sharp(buf, { raw: { width: info.width, height: info.height, channels: info.channels } })
  }
  return img
}

function outFormat(ext: string): { ext: string; apply: (img: Sharp) => Sharp } {
  const e = ext.toLowerCase()
  if (e === '.jpg' || e === '.jpeg') return { ext: '.jpg', apply: i => i.jpeg({ quality: 95 }) }
  if (e === '.tif' || e === '.tiff') return { ext: e, apply: i => i.tiff() }
  if (e === '.png') return { ext: '.png', apply: i => i.png() }
  // sharp can't write bmp/gif — those synthetics are written as png instead.
  return { ext: '.png', apply: i => i.png() }
}

function smoothstep(t: number): number { return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t) }

/** Alpha-blend a defect patch into the destination raw buffer. */
async function pasteInto(
  destBuf: Buffer, destInfo: { width: number; height: number; channels: number },
  srcFile: string, paste: PasteOp, opts: OptimizeOptions['copyPaste'],
): Promise<void> {
  const [bx, by, bw, bh] = paste.bbox
  const sImg = sharp(srcFile, { failOn: 'none' })
  const meta = await sImg.metadata()
  const sw = meta.width ?? 0; const sh = meta.height ?? 0
  const pad = opts.contextPad
  const ex = Math.max(0, Math.floor(bx) - pad); const ey = Math.max(0, Math.floor(by) - pad)
  const ew = Math.min(sw - ex, Math.ceil(bx + bw) + pad - ex)
  const eh = Math.min(sh - ey, Math.ceil(by + bh) + pad - ey)
  if (ew <= 0 || eh <= 0) return
  const pw = Math.max(1, Math.round(ew * paste.scale))
  const ph = Math.max(1, Math.round(eh * paste.scale))
  let patch = sImg.extract({ left: ex, top: ey, width: ew, height: eh }).resize(pw, ph, { fit: 'fill' })
  if (paste.hflip) patch = patch.flop()
  const ch = destInfo.channels
  patch = patch.toColorspace(ch === 1 ? 'b-w' : 'srgb').removeAlpha()
  let { data: patchBuf } = await patch.raw().toBuffer({ resolveWithObject: true })

  // Where the patch lands in the destination (the annotated box minus the pad).
  const boxX = Math.round(paste.box[0]); const boxY = Math.round(paste.box[1])
  const patchX = boxX - Math.round(pad * paste.scale); const patchY = boxY - Math.round(pad * paste.scale)

  const boxInPatchX = Math.round(pad * paste.scale)
  const boxInPatchY = Math.round(pad * paste.scale)
  const boxInPatchW = Math.round(paste.box[2]); const boxInPatchH = Math.round(paste.box[3])

  if (opts.matchBrightness) {
    // Gain so the patch's border ring matches the destination's ring mean.
    const ring = Math.max(1, Math.min(8, Math.floor(Math.min(pw, ph) / 4)))
    let pSum = 0, pN = 0, dSum = 0, dN = 0
    for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
      const onRing = x < ring || y < ring || x >= pw - ring || y >= ph - ring
      if (!onRing) continue
      const dx = patchX + x; const dy = patchY + y
      for (let c = 0; c < ch; c++) {
        pSum += patchBuf[(y * pw + x) * ch + c]; pN++
        if (dx >= 0 && dy >= 0 && dx < destInfo.width && dy < destInfo.height) {
          dSum += destBuf[(dy * destInfo.width + dx) * ch + c]; dN++
        }
      }
    }
    if (pN && dN) {
      const gain = Math.max(0.7, Math.min(1.4, (dSum / dN) / Math.max(1e-6, pSum / pN)))
      for (let i = 0; i < patchBuf.length; i++) patchBuf[i] = Math.max(0, Math.min(255, Math.round(patchBuf[i] * gain)))
    }
  }

  const ramp = Math.max(0.0001, opts.feather * Math.min(pw, ph))
  for (let y = 0; y < ph; y++) {
    const dy = patchY + y
    if (dy < 0 || dy >= destInfo.height) continue
    for (let x = 0; x < pw; x++) {
      const dx = patchX + x
      if (dx < 0 || dx >= destInfo.width) continue
      // alpha = 1 inside the box core; smoothstep to 0 over `ramp` px outside it.
      const dxIn = x - boxInPatchX; const dyIn = y - boxInPatchY
      const outside = Math.max(
        Math.max(-dxIn, dxIn - boxInPatchW),
        Math.max(-dyIn, dyIn - boxInPatchH),
      )
      const alpha = outside <= 0 ? 1 : 1 - smoothstep(outside / ramp)
      if (alpha <= 0) continue
      for (let c = 0; c < ch; c++) {
        const pi = (y * pw + x) * ch + c
        const di = (dy * destInfo.width + dx) * ch + c
        destBuf[di] = Math.round(destBuf[di] * (1 - alpha) + patchBuf[pi] * alpha)
      }
    }
  }
}

/**
 * Render one synthetic entry to a sharp pipeline (pre-encoding), plus the
 * output pixel size. Shared by executeOptimization and the sample endpoint.
 */
export async function renderSynthetic(
  s: SynthEntry, srcFile: string, srcW: number, srcH: number,
  sourceFileOf: (imageId: number) => string | null,
  rand: () => number, opts: OptimizeOptions,
): Promise<{ img: Sharp; outW: number; outH: number }> {
  if (s.kind === 'oversample') {
    let outW = srcW; let outH = srcH
    const geo = (s.ops ?? []).find((o): o is GeoOp => GEOMETRIC.includes(o.op as Transform))?.op
    if (geo && srcW && srcH) [outW, outH] = rotatedSize(geo, srcW, srcH)
    const rendered = await applyOps(srcFile, s.ops ?? [], rand)
    return { img: rendered, outW, outH }
  }
  const { data: destRaw, info } = await sharp(srcFile, { failOn: 'none' }).raw().toBuffer({ resolveWithObject: true })
  const dest = Buffer.from(destRaw)
  for (const paste of s.pastes ?? []) {
    const file = sourceFileOf(paste.sourceImageId)
    if (!file) continue
    await pasteInto(dest, { width: info.width, height: info.height, channels: info.channels }, file, paste, opts.copyPaste)
  }
  return { img: sharp(dest, { raw: { width: info.width, height: info.height, channels: info.channels } }), outW: info.width, outH: info.height }
}

export interface OptimizeReport {
  sourceDataset?: { id: string; name: string }
  annotationSha256: Record<string, string>
  options: OptimizeOptions
  summary: OptimizePlan['summary']
  totals: OptimizePlan['totals']
  removed: OptimizePlan['removed']
  synthetic: { file: string; kind: string; source: string; ops?: SynthOp[]; pastes?: number }[]
  warnings: string[]
}

/** Stage + rename; caller handles quota/name checks and the Dataset row. */
export async function executeOptimization(opts: OptimizeExecuteOpts & { sourceDataset?: { id: string; name: string } }): Promise<{ columns: { numClasses: number; numAnnotations: number; numTrainImages: number; numEvalImages: number; classStats: string; yamlConfig: string }; report: OptimizeReport; created: { datasetDir: string } }> {
  const { plan, splits, targetDir } = opts
  const parent = path.dirname(targetDir)
  await fsp.mkdir(parent, { recursive: true })
  const stage = await fsp.mkdtemp(path.join(parent, '.optimize-'))
  const stageTarget = path.join(stage, path.basename(targetDir))
  const trainDir = path.join(stageTarget, 'data', 'train')
  const valDir = path.join(stageTarget, 'data', 'val')
  const annoDir = path.join(stageTarget, 'data', 'annotations')
  await fsp.mkdir(trainDir, { recursive: true })
  await fsp.mkdir(valDir, { recursive: true })
  await fsp.mkdir(annoDir, { recursive: true })

  const rand = mulberry32(plan.options.seed)
  const trainById = new Map(splits.train.doc.images.map(im => [im.id, im]))
  const valById = new Map((splits.val?.doc.images ?? []).map(im => [im.id, im]))
  const work = Math.max(1, plan.keptTrainIds.length + plan.keptValIds.length + plan.synthetic.length)
  let done = 0
  const tick = () => { done++; opts.onProgress?.(done, work) }

  try {
    const fileHash = async (file: string) => createHash('sha256').update(await fsp.readFile(file)).digest('hex')
    const annotationSha256: Record<string, string> = {}
    for (const [k, s] of [['train', splits.train], ['val', splits.val]] as const) {
      if (s) annotationSha256[k] = await fileHash(s.annoPath).catch(() => '')
    }

    // ---- copy kept images + build output docs
    const outTrain: CocoDocEntry = { images: [], annotations: [], categories: splits.train.doc.categories }
    const outVal: CocoDocEntry | null = splits.val ? { images: [], annotations: [], categories: splits.val.doc.categories } : null
    const copyImage = async (image: { id: number; file_name: string }, srcDir: string, dstDir: string) => {
      const dst = path.join(dstDir, image.file_name)
      await fsp.mkdir(path.dirname(dst), { recursive: true })
      await fsp.copyFile(path.join(srcDir, image.file_name), dst)
      tick()
    }

    const trainIdMap = new Map<number, number>()
    let imgId = 1
    const keptSet = new Set(plan.keptTrainIds)
    for (const image of splits.train.doc.images) {
      if (!keptSet.has(image.id)) continue
      trainIdMap.set(image.id, imgId)
      outTrain.images.push({ ...image, id: imgId })
      imgId++
      await copyImage(image, splits.train.imageDir, trainDir)
    }
    let annId = 1
    for (const ann of splits.train.doc.annotations) {
      const nid = trainIdMap.get(ann.image_id)
      if (!nid || !validBbox(ann.bbox)) continue
      outTrain.annotations.push({ ...ann, id: annId++, image_id: nid })
    }

    const valIdMap = new Map<number, number>()
    if (outVal && splits.val) {
      const keptVal = new Set(plan.keptValIds)
      let vid = 1
      for (const image of splits.val.doc.images) {
        if (!keptVal.has(image.id)) continue
        valIdMap.set(image.id, vid)
        outVal.images.push({ ...image, id: vid })
        vid++
        await copyImage(image, splits.val.imageDir, valDir)
      }
      let vann = 1
      for (const ann of splits.val.doc.annotations) {
        const nid = valIdMap.get(ann.image_id)
        if (!nid || !validBbox(ann.bbox)) continue
        outVal.annotations.push({ ...ann, id: vann++, image_id: nid })
      }
    }

    // ---- synthetic images
    const reportSynth: OptimizeReport['synthetic'] = []
    for (const s of plan.synthetic) {
      const srcImage = trainById.get(s.sourceImageId)
      if (!srcImage) continue
      const srcFile = path.join(splits.train.imageDir, srcImage.file_name)
      const ext = path.extname(s.fileName)
      const fmt = outFormat(ext)
      const fileName = fmt.ext === ext.toLowerCase() ? s.fileName : s.fileName.slice(0, -ext.length) + fmt.ext
      const dst = path.join(trainDir, fileName)
      await fsp.mkdir(path.dirname(dst), { recursive: true })

      const { img, outW, outH } = await renderSynthetic(
        s, srcFile, srcImage.width ?? 0, srcImage.height ?? 0,
        id => { const im = trainById.get(id); return im ? path.join(splits.train.imageDir, im.file_name) : null },
        rand, plan.options,
      )
      await fsp.writeFile(dst, await fmt.apply(img).toBuffer())
      outTrain.images.push({ id: imgId++, file_name: fileName, width: outW, height: outH })
      for (const a of s.newAnnotations) {
        outTrain.annotations.push({ id: annId++, image_id: imgId - 1, category_id: a.category_id, bbox: a.bbox, segmentation: a.segmentation, area: a.area, iscrowd: 0 })
      }
      reportSynth.push({
        file: `data/train/${fileName}`, kind: s.kind, source: srcImage.file_name,
        ops: s.ops, pastes: s.pastes?.length,
      })
      tick()
    }

    await fsp.writeFile(path.join(annoDir, 'instance_train.json'), JSON.stringify(outTrain), 'utf-8')
    if (outVal) await fsp.writeFile(path.join(annoDir, 'instance_val.json'), JSON.stringify(outVal), 'utf-8')

    const classStats = JSON.stringify({ train: cocoClassStats(outTrain as never), eval: outVal ? cocoClassStats(outVal as never) : [] })
    const yamlConfig = generateDatasetYaml({
      name: path.basename(targetDir), format: 'COCO', numClasses: splits.train.doc.categories.length,
      datasetDir: targetDir, trainImagePath: 'data/train', trainAnnoPath: 'data/annotations/instance_train.json',
      evalImagePath: 'data/val', evalAnnoPath: 'data/annotations/instance_val.json',
    })

    const report: OptimizeReport = {
      sourceDataset: opts.sourceDataset,
      annotationSha256,
      options: plan.options,
      summary: plan.summary,
      totals: plan.totals,
      removed: plan.removed,
      synthetic: reportSynth,
      warnings: plan.warnings,
    }
    await fsp.writeFile(path.join(stageTarget, 'optimize-report.json'), JSON.stringify(report, null, 2), 'utf-8')

    if (fs.existsSync(targetDir)) throw new Error('Target dataset directory was created concurrently.')
    await fsp.rename(stageTarget, targetDir)

    return {
      columns: {
        numClasses: splits.train.doc.categories.length,
        numAnnotations: outTrain.annotations.length,
        numTrainImages: outTrain.images.length,
        numEvalImages: outVal?.images.length ?? 0,
        classStats, yamlConfig,
      },
      report,
      created: { datasetDir: targetDir },
    }
  } catch (error) {
    await fsp.rm(stage, { recursive: true, force: true }).catch(() => {})
    throw error
  } finally {
    await fsp.rm(stage, { recursive: true, force: true }).catch(() => {})
  }
}
