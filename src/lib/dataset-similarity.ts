/**
 * Dataset image-similarity engine (perceptual hash + CNN embeddings).
 *
 * Long-running work is tracked as background tasks on `globalThis` so dev-HMR
 * does not lose them; results are also persisted under
 * `<userDatabasePath>/.autotrain-analysis-cache/<datasetId>/` keyed by a
 * fingerprint of the annotation files (path + size + mtime), so unchanged
 * datasets reuse hashes/embeddings across restarts.
 *
 * pHash: 32×32 greyscale → 2D DCT-II → top-left 8×8 block, bit = coefficient
 * above the median (DC excluded) → 64-bit hash. Pairing is an exact
 * brute-force Hamming scan over a Uint32Array, chunked so the event loop
 * stays responsive (~20k images ⇒ ~2×10⁸ pairs, a few seconds).
 *
 * CNN: `torchtrain/tools/dataset_embed.py` emits candidate pairs
 * (cosine ≥ min_sim) which are filtered per requested threshold.
 */
import fs from 'fs'
import fsp from 'fs/promises'
import path from 'path'
import { spawn } from 'child_process'
import sharp from 'sharp'
import type { LoadedSplit } from './dataset-analysis'

export type SimilarityMethod = 'phash' | 'cnn'

export interface SimilarityItem {
  key: string            // `${split}/${file_name}`
  split: 'train' | 'val'
  fileName: string
  path: string           // absolute image path
  annotations: number
  classNames: string[]
  /** Image pixel size; 0 when the COCO entry lacks width/height. */
  W: number
  H: number
  /**
   * Valid annotation boxes, normalised to [0,1] by the image size when known
   * (raw pixels otherwise). Used by annotation-aware matching.
   */
  boxes: { c: number; x: number; y: number; w: number; h: number }[]
}

export interface SimilarityTask {
  status: 'running' | 'done' | 'error'
  processed: number
  total: number
  error?: string
  startedAt: number
  method: SimilarityMethod
  cached: boolean
  items?: SimilarityItem[]
  hashes?: Uint32Array   // 2*N uint32 (lo,hi) for phash
  pairs?: [number, number, number][]  // cnn: [i, j, cosine]
  failed: string[]
}

interface TaskStore { tasks?: Map<string, SimilarityTask>; groups?: Map<string, GroupedResult> }
const store = globalThis as unknown as { __autotrainSimilarity?: TaskStore }
store.__autotrainSimilarity ??= {}
store.__autotrainSimilarity.tasks ??= new Map()
store.__autotrainSimilarity.groups ??= new Map()

export const similarityTasks = store.__autotrainSimilarity.tasks
const groupMemo = store.__autotrainSimilarity.groups

export function similarityCacheDir(userDatabasePath: string, datasetId: string): string {
  // Outside the per-user folders so cached hashes do not count against quota.
  return path.join(userDatabasePath, '.autotrain-analysis-cache', datasetId)
}

export function splitFingerprint(splits: { train: LoadedSplit; val: LoadedSplit | null }): string {
  const fp = (s: LoadedSplit | null) => {
    if (!s) return null
    try {
      const st = fs.statSync(s.annoPath)
      return { annoPath: s.annoPath, size: st.size, mtimeMs: st.mtimeMs, imageDir: s.imageDir }
    } catch {
      return { annoPath: s.annoPath, missing: true, imageDir: s.imageDir }
    }
  }
  return JSON.stringify({ train: fp(splits.train), val: fp(splits.val) })
}

/** Flatten both splits into similarity items (`key` = `${split}/${file_name}`). */
export function buildSimilarityItems(splits: { train: LoadedSplit; val: LoadedSplit | null }): SimilarityItem[] {
  const items: SimilarityItem[] = []
  for (const [splitName, split] of [['train', splits.train], ['val', splits.val]] as const) {
    if (!split) continue
    const catName = new Map(split.doc.categories.map(c => [c.id, c.name]))
    const imageById = new Map(split.doc.images.map(im => [im.id, im]))
    const perImage = new Map<number, { count: number; classes: Set<string>; boxes: { c: number; x: number; y: number; w: number; h: number }[] }>()
    for (const ann of split.doc.annotations) {
      const image = imageById.get(ann.image_id)
      if (!image) continue
      const entry = perImage.get(ann.image_id) ?? { count: 0, classes: new Set<string>(), boxes: [] }
      entry.count++
      entry.classes.add(catName.get(ann.category_id) ?? String(ann.category_id))
      const raw = Array.isArray(ann.bbox) ? ann.bbox as number[] : null
      if (raw && raw.length === 4 && raw.every(v => typeof v === 'number' && Number.isFinite(v)) && raw[2] > 0 && raw[3] > 0) {
        const W = image.width ?? 0; const H = image.height ?? 0
        const k = W > 0 && H > 0 ? { x: 1 / W, y: 1 / H } : { x: 1, y: 1 }
        entry.boxes.push({ c: ann.category_id, x: raw[0] * k.x, y: raw[1] * k.y, w: raw[2] * k.x, h: raw[3] * k.y })
      }
      perImage.set(ann.image_id, entry)
    }
    for (const image of split.doc.images) {
      const entry = perImage.get(image.id)
      items.push({
        key: `${splitName}/${image.file_name}`,
        split: splitName,
        fileName: image.file_name,
        path: path.join(split.imageDir, image.file_name),
        annotations: entry?.count ?? 0,
        classNames: entry ? [...entry.classes].sort() : [],
        W: image.width ?? 0,
        H: image.height ?? 0,
        boxes: entry?.boxes ?? [],
      })
    }
  }
  return items
}

/* ------------------------------ pHash ------------------------------ */

// DCT-II basis for a 32×32 input reduced to the top-left 8×8 spectrum.
const DCT_COS: Float64Array[] = []
for (let u = 0; u < 8; u++) {
  const row = new Float64Array(32)
  for (let x = 0; x < 32; x++) row[x] = Math.cos(((2 * x + 1) * u * Math.PI) / 64)
  DCT_COS.push(row)
}

async function phashOf(file: string): Promise<{ hi: number; lo: number }> {
  const { data } = await sharp(file).greyscale().resize(32, 32, { fit: 'fill' }).raw().toBuffer({ resolveWithObject: true })
  // 2D DCT: tmp = C·img (8×32), then dct = tmp·Cᵀ (8×8).
  const tmp = new Float64Array(8 * 32)
  for (let u = 0; u < 8; u++) {
    const cu = DCT_COS[u]
    for (let y = 0; y < 32; y++) {
      let acc = 0
      for (let x = 0; x < 32; x++) acc += cu[x] * data[y * 32 + x]
      tmp[u * 32 + y] = acc
    }
  }
  const coef = new Float64Array(64)
  for (let u = 0; u < 8; u++) {
    for (let v = 0; v < 8; v++) {
      const cv = DCT_COS[v]
      let acc = 0
      for (let y = 0; y < 32; y++) acc += tmp[u * 32 + y] * cv[y]
      coef[u * 8 + v] = acc
    }
  }
  const rest = [...coef.slice(1)].sort((a, b) => a - b)
  const med = rest.length % 2 ? rest[(rest.length - 1) / 2] : (rest[rest.length / 2 - 1] + rest[rest.length / 2]) / 2
  let lo = 0; let hi = 0
  for (let i = 0; i < 64; i++) {
    if (coef[i] > med) {
      if (i < 32) lo |= 1 << i
      else hi |= 1 << (i - 32)
    }
  }
  return { hi: hi >>> 0, lo: lo >>> 0 }
}

export function hashToHex(hi: number, lo: number): string {
  return (hi >>> 0).toString(16).padStart(8, '0') + (lo >>> 0).toString(16).padStart(8, '0')
}

export function hexToHash(hex: string): { hi: number; lo: number } {
  return { hi: parseInt(hex.slice(0, 8), 16) >>> 0, lo: parseInt(hex.slice(8, 16), 16) >>> 0 }
}

function popcount32(x: number): number {
  x = x - ((x >> 1) & 0x55555555)
  x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
  x = (x + (x >> 4)) & 0x0f0f0f0f
  return ((x * 0x01010101) >>> 24)
}

/** Hash every readable item (concurrency 8); failures land in `failed`. */
export async function computePhashes(items: SimilarityItem[], onProgress?: (done: number) => void): Promise<{ hashes: Uint32Array; hashedItems: SimilarityItem[]; failed: string[] }> {
  const hashes = new Uint32Array(items.length * 2)
  const ok = new Uint8Array(items.length)
  const failed: string[] = []
  let cursor = 0; let done = 0
  const worker = async () => {
    while (cursor < items.length) {
      const i = cursor++
      try {
        const h = await phashOf(items[i].path)
        hashes[i * 2] = h.hi
        hashes[i * 2 + 1] = h.lo
        ok[i] = 1
      } catch {
        failed.push(items[i].fileName)
      }
      done++
      if (onProgress && done % 25 === 0) onProgress(done)
    }
  }
  await Promise.all(Array.from({ length: Math.min(8, items.length) }, () => worker()))
  onProgress?.(done)
  // Compact failed entries out so hash indices stay dense against hashedItems.
  let w = 0
  const hashedItems: SimilarityItem[] = []
  for (let i = 0; i < items.length; i++) {
    if (!ok[i]) continue
    hashes[w * 2] = hashes[i * 2]; hashes[w * 2 + 1] = hashes[i * 2 + 1]
    hashedItems.push(items[i])
    w++
  }
  return { hashes: hashes.subarray(0, w * 2), hashedItems, failed }
}

/* --------------------- annotation-aware matching --------------------- */

function iouBox(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): number {
  const x1 = Math.max(a.x, b.x); const y1 = Math.max(a.y, b.y)
  const x2 = Math.min(a.x + a.w, b.x + b.w); const y2 = Math.min(a.y + a.h, b.y + b.h)
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  if (inter <= 0) return 0
  return inter / (a.w * a.h + b.w * b.h - inter)
}

/**
 * Whether two images carry compatible annotations: identical per-class box
 * counts and a one-to-one greedy box matching where every pair overlaps with
 * IoU ≥ 0.5 (boxes are normalised by each image's own size, so this is
 * resolution-independent). Two annotation-free images are compatible.
 */
export function annotationsCompatible(a: SimilarityItem, b: SimilarityItem): boolean {
  if (a.boxes.length !== b.boxes.length) return false
  if (a.boxes.length === 0) return true
  const perClass = (it: SimilarityItem) => {
    const m = new Map<number, { x: number; y: number; w: number; h: number }[]>()
    for (const box of it.boxes) {
      const list = m.get(box.c) ?? []
      list.push(box)
      m.set(box.c, list)
    }
    return m
  }
  const ac = perClass(a); const bc = perClass(b)
  if (ac.size !== bc.size) return false
  for (const [cls, boxesA] of ac) {
    const boxesB = bc.get(cls)
    if (!boxesB || boxesB.length !== boxesA.length) return false
    const used = new Set<number>()
    for (const ba of boxesA) {
      let best = -1; let bestIoU = 0.5
      for (let j = 0; j < boxesB.length; j++) {
        if (used.has(j)) continue
        const v = iouBox(ba, boxesB[j])
        if (v >= bestIoU) { best = j; bestIoU = v }
      }
      if (best < 0) return false
      used.add(best)
    }
  }
  return true
}

/* --------------------------- grouping --------------------------- */

export interface SimilarityMember { key: string; split: string; fileName: string; path: string; annotations: number; classNames: string[]; score: number }
export interface SimilarityGroup {
  id: number; crossSplit: boolean; memberCount: number
  members: SimilarityMember[]; keeperKey: string; removeKeys: string[]
}
export interface GroupedResult {
  method: SimilarityMethod; threshold: number; annotationAware: boolean
  totalImages: number; failed: number
  groups: SimilarityGroup[]; groupCount: number; imagesInGroups: number
  crossSplitGroups: number; suggestedRemoveKeys: string[]
}

/**
 * Leader (keeper-centric) clustering — deliberately NOT transitive: union-find
 * chains near-identical AOI images into one giant group, so `A≈B` and `B≈C`
 * would mark A and C duplicates of each other even when they are not. Instead
 * each still-unassigned item in priority order (val first, then annotations
 * desc, then key asc — the same rule as the keeper choice) becomes a leader
 * and absorbs every still-unassigned item within threshold OF THE LEADER.
 * `score` is always the distance/similarity to the leader.
 */
async function leaderCluster(
  items: SimilarityItem[],
  method: SimilarityMethod,
  threshold: number,
  annotationAware: boolean,
  failedCount: number,
  candidates: (leader: number) => Iterable<number>,
  within: (leader: number, other: number) => number | null,
): Promise<GroupedResult> {
  const order = items.map((_, i) => i).sort((a, b) => {
    const A = items[a]; const B = items[b]
    if ((A.split === 'val') !== (B.split === 'val')) return A.split === 'val' ? -1 : 1
    return B.annotations - A.annotations || A.key.localeCompare(B.key)
  })
  const assigned = new Uint8Array(items.length)
  const groups: SimilarityGroup[] = []
  const suggestedRemoveKeys: string[] = []
  let imagesInGroups = 0; let crossSplitGroups = 0
  let sinceYield = 0

  for (const leader of order) {
    if (assigned[leader]) continue
    // Dense scans (pHash) are O(N) per leader — breathe every few leaders.
    if (++sinceYield >= 64) { sinceYield = 0; await new Promise(resolve => setImmediate(resolve)) }
    const absorbed: { idx: number; score: number }[] = []
    for (const j of candidates(leader)) {
      if (j === leader || assigned[j]) continue
      const s = within(leader, j)
      if (s === null) continue
      if (annotationAware && !annotationsCompatible(items[leader], items[j])) continue
      absorbed.push({ idx: j, score: s })
    }
    if (absorbed.length === 0) continue
    assigned[leader] = 1
    for (const m of absorbed) assigned[m.idx] = 1

    const memberIdxs = [leader, ...absorbed.map(m => m.idx)]
    imagesInGroups += memberIdxs.length
    const crossSplit = memberIdxs.some(i => items[i].split === 'train') && memberIdxs.some(i => items[i].split === 'val')
    if (crossSplit) crossSplitGroups++
    const keeperKey = items[leader].key
    const removeKeys = absorbed.map(m => items[m.idx].key).sort()
    suggestedRemoveKeys.push(...removeKeys)
    const li = items[leader]
    const members: SimilarityMember[] = [
      { key: li.key, split: li.split, fileName: li.fileName, path: li.path, annotations: li.annotations, classNames: li.classNames, score: 0 },
      ...absorbed
        .sort((a, b) => items[a.idx].key.localeCompare(items[b.idx].key))
        .slice(0, 49)
        .map(m => {
          const it = items[m.idx]
          return { key: it.key, split: it.split, fileName: it.fileName, path: it.path, annotations: it.annotations, classNames: it.classNames, score: m.score }
        }),
    ]
    groups.push({ id: groups.length + 1, crossSplit, memberCount: memberIdxs.length, members, keeperKey, removeKeys })
  }
  groups.sort((a, b) => b.memberCount - a.memberCount)
  groups.forEach((g, i) => { g.id = i + 1 })
  return {
    method, threshold, annotationAware,
    totalImages: items.length, failed: failedCount,
    groups: groups.slice(0, 500), groupCount: groups.length, imagesInGroups, crossSplitGroups,
    suggestedRemoveKeys: suggestedRemoveKeys.sort(),
  }
}

/** pHash leader clustering: direct Hamming scan over the dense Uint32Array. */
export async function clusterPhash(
  items: SimilarityItem[], hashes: Uint32Array, maxDistance: number, annotationAware: boolean, failedCount: number,
): Promise<GroupedResult> {
  const n = items.length
  return leaderCluster(items, 'phash', maxDistance, annotationAware, failedCount,
    () => { const arr = new Array<number>(n); for (let i = 0; i < n; i++) arr[i] = i; return arr },
    (l, j) => {
      const d = popcount32(hashes[l * 2] ^ hashes[j * 2]) + popcount32(hashes[l * 2 + 1] ^ hashes[j * 2 + 1])
      return d <= maxDistance ? d : null
    })
}

/** CNN leader clustering over the script's pair list (cosine ≥ minSim). */
export function clusterCnn(
  items: SimilarityItem[], pairs: [number, number, number][], minSim: number, annotationAware: boolean, failedCount: number,
): Promise<GroupedResult> {
  const adjacency = new Map<number, [number, number][]>()
  for (const [i, j, s] of pairs) {
    if (s < minSim) continue
    const li = adjacency.get(i) ?? []; li.push([j, s]); adjacency.set(i, li)
    const lj = adjacency.get(j) ?? []; lj.push([i, s]); adjacency.set(j, lj)
  }
  return leaderCluster(items, 'cnn', minSim, annotationAware, failedCount,
    leader => (adjacency.get(leader) ?? []).map(([j]) => j),
    (l, j) => {
      const edge = (adjacency.get(l) ?? []).find(([k]) => k === j)
      return edge ? edge[1] : null
    })
}

/* ------------------------------ CNN ------------------------------ */

export interface CnnOutput { model: string; pairs: [number, number, number][]; failed: string[] }

/** Spawn dataset_embed.py; resolves with the parsed output JSON. */
export function runEmbeddingScript(
  python: string, script: string, listFile: string, outFile: string,
  opts: { minSim: number; topk: number; batch: number; cwd: string; total: number; onProgress?: (done: number, total: number) => void },
): Promise<CnnOutput> {
  return new Promise((resolve, reject) => {
    const args = [script, '--list', listFile, '--out', outFile, '--min_sim', String(opts.minSim), '--topk', String(opts.topk), '--batch', String(opts.batch)]
    const child = spawn(python, args, { cwd: opts.cwd, windowsHide: true, env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8' } })
    let stderrTail = ''
    let buf = ''
    child.stdout.on('data', (chunk: Buffer) => {
      buf += chunk.toString('utf8')
      const lines = buf.split(/\r?\n/)
      buf = lines.pop() ?? ''
      for (const line of lines) {
        const m = /^PROGRESS\s+(\d+)\s+(\d+)/.exec(line.trim())
        if (m) opts.onProgress?.(Number(m[1]), Number(m[2]))
      }
    })
    child.stderr.on('data', (chunk: Buffer) => { stderrTail = (stderrTail + chunk.toString('utf8')).slice(-8000) })
    const timer = setTimeout(() => { child.kill(); reject(new Error('Embedding script timed out.')) }, 4 * 60 * 60 * 1000)
    child.on('error', error => { clearTimeout(timer); reject(error) })
    child.on('close', code => {
      clearTimeout(timer)
      if (code !== 0) { reject(new Error(stderrTail || `dataset_embed.py failed (${code})`)); return }
      fsp.readFile(outFile, 'utf-8')
        .then(text => resolve(JSON.parse(text) as CnnOutput))
        .catch(reject)
    })
  })
}

/* --------------------------- grouping --------------------------- */

export interface SimilarityMember { key: string; split: string; fileName: string; path: string; annotations: number; classNames: string[]; score: number }
export function invalidateGroupMemo(datasetId: string, method: SimilarityMethod): void {
  const prefix = `${datasetId}:${method}:`
  for (const key of [...groupMemo.keys()]) if (key.startsWith(prefix)) groupMemo.delete(key)
}

export function memoizedGroups(key: string, build: () => Promise<GroupedResult> | GroupedResult): Promise<GroupedResult> | GroupedResult {
  const hit = groupMemo.get(key)
  if (hit) return hit
  const built = build()
  if (built instanceof Promise) {
    return built.then(result => { groupMemo.set(key, result); return result })
  }
  groupMemo.set(key, built)
  return built
}

/* ------------------------- cache files ------------------------- */

interface PhashCache { fingerprint: string; keys: string[]; hashes: (string | null)[]; failed: string[] }
interface CnnCache extends CnnOutput { fingerprint: string; keys: string[] }

export function readPhashCache(dir: string): PhashCache | null {
  try { return JSON.parse(fs.readFileSync(path.join(dir, 'phash.json'), 'utf-8')) } catch { return null }
}
export function readCnnCache(dir: string): CnnCache | null {
  try { return JSON.parse(fs.readFileSync(path.join(dir, 'cnn.json'), 'utf-8')) } catch { return null }
}
export function writePhashCache(dir: string, cache: PhashCache): void {
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(path.join(dir, 'phash.json'), JSON.stringify(cache))
}
export function writeCnnCache(dir: string, cache: CnnCache): void {
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(path.join(dir, 'cnn.json'), JSON.stringify(cache))
}

/* --------------------- python env resolution --------------------- */

const TORCH_FRAMEWORKS = ['TorchDet', 'TorchSeg', 'TorchOBB', 'TorchPose', 'TorchAnomaly'] as const

export function resolveTorchPython(
  config: { frameworkPythonMappings?: string | null; gpuPythonMappings?: string | null } | null,
  resolve: (framework: string, gpu: string, cfg: typeof config) => { pythonPath: string | null; source: string },
): string | null {
  for (const framework of TORCH_FRAMEWORKS) {
    const { pythonPath, source } = resolve(framework, '0', config)
    if (pythonPath && source.startsWith('frameworkPythonMappings')) return pythonPath
  }
  return null
}
