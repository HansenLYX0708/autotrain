// Synthetic end-to-end test for src/lib/dataset-optimize.ts.
// Builds a tiny COCO dataset with known bright rectangles, runs the optimizer,
// and asserts geometry (bbox region brightness), copy-paste fidelity and
// plan determinism. Run: npx tsx scripts/test-optimize-synth.ts
import { promises as fsp } from 'fs'
import path from 'path'
import os from 'os'
import sharp from 'sharp'
import {
  planOptimization, executeOptimization, type OptimizeOptions, type GeoOp,
} from '../src/lib/dataset-optimize'
import type { LoadedSplit, CocoDocEntry } from '../src/lib/dataset-analysis'

const DARK = 30, BRIGHT = 230

async function makeImage(file: string, W: number, H: number, rects: [number, number, number, number][]) {
  const px = Buffer.alloc(W * H, DARK)
  for (const [x, y, w, h] of rects)
    for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) px[j * W + i] = BRIGHT
  await sharp(px, { raw: { width: W, height: H, channels: 1 } }).png().toFile(file)
}

async function meanIn(file: string, x: number, y: number, w: number, h: number) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true })
  let sum = 0, n = 0
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y))
  const x1 = Math.min(info.width, Math.ceil(x + w)), y1 = Math.min(info.height, Math.ceil(y + h))
  for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) {
    for (let c = 0; c < info.channels; c++) { sum += data[(j * info.width + i) * info.channels + c]; n++ }
  }
  return n ? sum / n : 0
}

function baseOpts(seed: number): OptimizeOptions {
  return {
    removeKeys: [],
    undersample: { enabled: false, maxInstancesPerClass: 100, maxBackgroundImages: null },
    oversample: { enabled: false, targetInstancesPerClass: 10, classIds: [], maxCopiesPerImage: 3, transforms: [] },
    copyPaste: {
      enabled: false, classIds: [], targetInstancesPerClass: 10, maxPastesPerImage: 2,
      placement: 'original', jitter: 0.1, feather: 0.15, scaleRange: [0.9, 1.1],
      hflipProb: 0, destination: 'background', contextPad: 4, matchBrightness: true,
    },
    seed,
  }
}

let failures = 0
function check(name: string, cond: boolean, extra = '') {
  if (cond) console.log(`  PASS ${name}`)
  else { failures++; console.log(`  FAIL ${name} ${extra}`) }
}

async function main() {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'opt-synth-'))
  const trainDir = path.join(root, 'data', 'train')
  const valDir = path.join(root, 'data', 'val')
  const annoDir = path.join(root, 'data', 'annotations')
  await fsp.mkdir(trainDir, { recursive: true }); await fsp.mkdir(valDir, { recursive: true }); await fsp.mkdir(annoDir, { recursive: true })

  const W = 100, H = 80
  const rect1: [number, number, number, number] = [10, 20, 30, 20]
  const rect2: [number, number, number, number] = [50, 10, 20, 30]
  await makeImage(path.join(trainDir, 'img1.png'), W, H, [rect1])
  await makeImage(path.join(trainDir, 'img2.png'), W, H, [])
  await makeImage(path.join(valDir, 'v1.png'), W, H, [rect2])

  const train: CocoDocEntry = {
    images: [
      { id: 1, file_name: 'img1.png', width: W, height: H },
      { id: 2, file_name: 'img2.png', width: W, height: H },
    ],
    annotations: [{ id: 1, image_id: 1, category_id: 1, bbox: [...rect1] }],
    categories: [{ id: 1, name: 'defect' }],
  }
  const val: CocoDocEntry = {
    images: [{ id: 1, file_name: 'v1.png', width: W, height: H }],
    annotations: [{ id: 1, image_id: 1, category_id: 1, bbox: [...rect2] }],
    categories: train.categories,
  }
  const trainAnno = path.join(annoDir, 'instance_train.json')
  const valAnno = path.join(annoDir, 'instance_val.json')
  await fsp.writeFile(trainAnno, JSON.stringify(train))
  await fsp.writeFile(valAnno, JSON.stringify(val))
  const splits: { train: LoadedSplit; val: LoadedSplit } = {
    train: { doc: train, annoPath: trainAnno, imageDir: trainDir },
    val: { doc: val, annoPath: valAnno, imageDir: valDir },
  }

  // --- determinism ---
  const o = baseOpts(42)
  o.oversample = { ...o.oversample, enabled: true, targetInstancesPerClass: 5, transforms: ['hflip', 'rot90', 'brightness'] }
  const p1 = planOptimization(train, val, o)
  const p2 = planOptimization(train, val, o)
  check('plan deterministic', JSON.stringify(p1) === JSON.stringify(p2))

  // --- each geometric transform ---
  for (const t of ['hflip', 'vflip', 'rot90', 'rot180', 'rot270'] as GeoOp['op'][]) {
    const opts = baseOpts(7)
    opts.oversample = { ...opts.oversample, enabled: true, targetInstancesPerClass: 3, classIds: [1], maxCopiesPerImage: 2, transforms: [t] }
    const plan = planOptimization(train, val, opts)
    const synth = plan.synthetic.filter(s => s.kind === 'oversample')
    if (!synth.length) { check(`geo ${t} produced a copy`, false); continue }
    const targetDir = path.join(root, 'out-' + t)
    const res = await executeOptimization({ plan, splits, targetDir })
    const outDoc: CocoDocEntry = JSON.parse(await fsp.readFile(path.join(targetDir, 'data/annotations/instance_train.json'), 'utf8'))
    const newAnns = outDoc.annotations.filter(a => (a.id ?? 0) > 1)
    const newImgs = outDoc.images.filter(im => im.file_name.includes('__aug'))
    check(`geo ${t} one synthetic image`, newImgs.length === synth.length, `got ${newImgs.length}`)
    const ann = newAnns.find(a => a.category_id === 1)
    const im = outDoc.images.find(i => i.id === ann?.image_id)!
    const file = path.join(targetDir, 'data/train', im.file_name)
    const meta = await sharp(file).metadata()
    const swap = t === 'rot90' || t === 'rot270'
    check(`geo ${t} size ${swap ? 'swapped' : 'same'}`, (meta.width === (swap ? H : W)) && (meta.height === (swap ? W : H)), `${meta.width}x${meta.height}`)
    const m = await meanIn(file, ann!.bbox![0] as number, ann!.bbox![1] as number, ann!.bbox![2] as number, ann!.bbox![3] as number)
    check(`geo ${t} bbox region bright`, m > 150, `mean=${m.toFixed(0)}`)
    void res
  }

  // --- photometric ops produce a decodable encoded image (regression: raw
  // output used to be re-wrapped as encoded and crash) ---
  for (const t of ['contrast', 'noise', 'brightness', 'blur'] as const) {
    const opts = baseOpts(11)
    opts.oversample = { ...opts.oversample, enabled: true, targetInstancesPerClass: 3, classIds: [1], maxCopiesPerImage: 2, transforms: [t] }
    const plan = planOptimization(train, val, opts)
    const targetDir = path.join(root, 'out-ph-' + t)
    await executeOptimization({ plan, splits, targetDir })
    const outDoc: CocoDocEntry = JSON.parse(await fsp.readFile(path.join(targetDir, 'data/annotations/instance_train.json'), 'utf8'))
    const im = outDoc.images.find(i => i.file_name.includes('__aug'))
    const meta = await sharp(path.join(targetDir, 'data/train', im!.file_name)).metadata()
    check(`photo ${t} output decodable`, meta.width === W && meta.height === H, `${meta.width}x${meta.height}`)
  }

  // --- copy-paste ---
  {
    const opts = baseOpts(9)
    opts.copyPaste = { ...opts.copyPaste, enabled: true, classIds: [1], targetInstancesPerClass: 3, maxPastesPerImage: 2, destination: 'background' }
    const plan = planOptimization(train, val, opts)
    const cp = plan.synthetic.filter(s => s.kind === 'copypaste')
    check('copy-paste produced entries', cp.length > 0, `${cp.length}`)
    const targetDir = path.join(root, 'out-cp')
    await executeOptimization({ plan, splits, targetDir })
    const outDoc: CocoDocEntry = JSON.parse(await fsp.readFile(path.join(targetDir, 'data/annotations/instance_train.json'), 'utf8'))
    const cpAnns = outDoc.annotations.filter(a => (a.id ?? 0) > 0 && outDoc.images.find(i => i.id === a.image_id)?.file_name.includes('__cp'))
    let allBright = true, detail = ''
    for (const a of cpAnns) {
      const im = outDoc.images.find(i => i.id === a.image_id)!
      const m = await meanIn(path.join(targetDir, 'data/train', im.file_name), a.bbox![0] as number, a.bbox![1] as number, a.bbox![2] as number, a.bbox![3] as number)
      if (m < 120) { allBright = false; detail += ` ${im.file_name}:${m.toFixed(0)}` }
    }
    check('copy-paste pasted boxes bright', cpAnns.length > 0 && allBright, detail || `${cpAnns.length} anns`)
    // bbox inside bounds
    const bad = cpAnns.filter(a => { const im = outDoc.images.find(i => i.id === a.image_id)!; const b = a.bbox as number[]; return b[0] < 0 || b[1] < 0 || b[0] + b[2] > im.width! || b[1] + b[3] > im.height! })
    check('copy-paste boxes in bounds', bad.length === 0, `${bad.length}`)
  }

  // --- removal + undersample ---
  {
    const opts = baseOpts(5)
    opts.removeKeys = ['train/img2.png']
    const plan = planOptimization(train, val, opts)
    check('removeKeys removes image', plan.totals.trainImagesAfter === 1 && plan.removed.some(r => r.key === 'train/img2.png'))
  }

  await fsp.rm(root, { recursive: true, force: true })
  console.log(failures ? `\n${failures} FAILURES` : '\nALL PASS')
  process.exit(failures ? 1 : 0)
}

main().catch(e => { console.error(e); process.exit(1) })
