import { NextRequest, NextResponse } from 'next/server'
import { requireAdmin } from '@/lib/auth'
import path from 'path'
import fs from 'fs'
import { resolvePythonPath } from '@/lib/frameworks'
import { loadCocoSplits } from '@/lib/dataset-analysis'
import type { MergeRow } from '@/lib/dataset-merge'
import { loadAnalysisDataset } from '@/app/api/datasets/analysis/route'
import {
  buildSimilarityItems, splitFingerprint, similarityCacheDir, similarityTasks,
  computePhashes, clusterPhash, clusterCnn, runEmbeddingScript, memoizedGroups,
  readPhashCache, readCnnCache, writePhashCache, writeCnnCache,
  resolveTorchPython, hexToHash, hashToHex, invalidateGroupMemo,
  type SimilarityMethod, type SimilarityTask, type SimilarityItem, type GroupedResult,
} from '@/lib/dataset-similarity'

export const runtime = 'nodejs'
export const maxDuration = 300

const CNN_MIN_SIM_FLOOR = 0.85

function taskKey(datasetId: string, method: SimilarityMethod) {
  return `${datasetId}:${method}`
}

function clampThreshold(method: SimilarityMethod, raw: string | number | null | undefined): number {
  if (method === 'phash') {
    const v = Math.floor(Number(raw ?? 6))
    return Number.isFinite(v) ? Math.min(16, Math.max(0, v)) : 6
  }
  const v = Number(raw ?? 0.95)
  return Number.isFinite(v) ? Math.min(0.999, Math.max(CNN_MIN_SIM_FLOOR, v)) : 0.95
}

/** Build the GET payload, computing groups at `threshold` when done. */
async function resultPayload(task: SimilarityTask, datasetId: string, method: SimilarityMethod, threshold: number, annotationAware: boolean) {
  const base = {
    status: task.status, processed: task.processed, total: task.total,
    error: task.error, cached: task.cached,
  }
  if (task.status !== 'done' || !task.items) return base
  const memoKey = `${datasetId}:${method}:${threshold}:${annotationAware ? 1 : 0}`
  const result = await memoizedGroups(memoKey, () =>
    method === 'phash'
      ? clusterPhash(task.items!, task.hashes ?? new Uint32Array(0), threshold, annotationAware, task.failed.length)
      : clusterCnn(task.items!, task.pairs ?? [], threshold, annotationAware, task.failed.length)
  ) as GroupedResult
  return { ...base, result }
}

/** Materialise a done task from a cache file, or null when no valid cache. */
function taskFromCache(datasetId: string, method: SimilarityMethod, dir: string, fingerprint: string, items: SimilarityItem[]): SimilarityTask | null {
  if (method === 'phash') {
    const cache = readPhashCache(dir)
    if (!cache || cache.fingerprint !== fingerprint) return null
    const byKey = new Map(items.map(it => [it.key, it]))
    // Re-densify: only items whose cache entry has a hash participate.
    const hashedItems: SimilarityItem[] = []
    const hashes = new Uint32Array(cache.keys.length * 2)
    let w = 0
    cache.keys.forEach((key, i) => {
      const item = byKey.get(key)
      const hex = cache.hashes[i]
      if (item === undefined || !hex) return
      const { hi, lo } = hexToHash(hex)
      hashes[w * 2] = hi; hashes[w * 2 + 1] = lo
      hashedItems.push(item)
      w++
    })
    return {
      status: 'done', processed: items.length, total: items.length, startedAt: Date.now(),
      method, cached: true, items: hashedItems, hashes: hashes.subarray(0, w * 2), failed: cache.failed ?? [],
    }
  }
  const cache = readCnnCache(dir)
  if (!cache || cache.fingerprint !== fingerprint) return null
  const indexOf = new Map(items.map((it, i) => [it.path, i]))
  // pairs index into cache.keys (the surviving path list written by the script)
  const pairs: [number, number, number][] = []
  for (const [i, j, s] of cache.pairs ?? []) {
    const a = indexOf.get(cache.keys[i]); const b = indexOf.get(cache.keys[j])
    if (a !== undefined && b !== undefined) pairs.push([a, b, s])
  }
  return {
    status: 'done', processed: items.length, total: items.length, startedAt: Date.now(),
    method, cached: true, items, pairs, failed: cache.failed ?? [],
  }
}

async function runPhashTask(task: SimilarityTask, items: SimilarityItem[], dir: string, fingerprint: string) {
  const { hashes, hashedItems, failed } = await computePhashes(items, done => { task.processed = done })
  task.hashes = hashes
  task.items = hashedItems
  task.failed = failed
  // Cache rows align with `items` (null for unreadable), matching the spec file shape.
  const denseHex = new Map<string, string>()
  for (let i = 0; i < hashedItems.length; i++) {
    denseHex.set(hashedItems[i].key, hashToHex(hashes[i * 2], hashes[i * 2 + 1]))
  }
  writePhashCache(dir, {
    fingerprint,
    keys: items.map(it => it.key),
    hashes: items.map(it => denseHex.get(it.key) ?? null),
    failed,
  })
  task.status = 'done'
  task.processed = task.total
}

async function runCnnTask(task: SimilarityTask, items: SimilarityItem[], dir: string, fingerprint: string, python: string, torchPath: string) {
  const listFile = path.join(dir, 'images.txt')
  const outFile = path.join(dir, 'cnn-out.json')
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(listFile, items.map(it => it.path).join('\n'), 'utf-8')
  const out = await runEmbeddingScript(python, path.join(torchPath, 'tools/dataset_embed.py'), listFile, outFile, {
    minSim: CNN_MIN_SIM_FLOOR, topk: 30, batch: 64, cwd: torchPath, total: items.length,
    onProgress: (done, total) => { task.processed = done; task.total = total },
  })
  // Pairs index into the surviving list in `outFile.keys.json` (paths).
  let keys: string[] = []
  try { keys = JSON.parse(fs.readFileSync(outFile + '.keys.json', 'utf-8')) } catch { keys = [] }
  const indexOf = new Map(items.map((it, i) => [it.path, i]))
  task.pairs = (out.pairs ?? [])
    .map(([i, j, s]) => [indexOf.get(keys[i])!, indexOf.get(keys[j])!, s] as [number, number, number])
    .filter(([a, b]) => a !== undefined && b !== undefined)
  task.items = items
  task.failed = out.failed ?? []
  writeCnnCache(dir, { fingerprint, keys: items.map(it => it.path), pairs: task.pairs, failed: task.failed, model: out.model })
  task.status = 'done'
  task.processed = task.total
  fs.rmSync(outFile, { force: true })
  fs.rmSync(outFile + '.keys.json', { force: true })
}

async function prepare(request: NextRequest, datasetId: string, method: SimilarityMethod) {
  const loaded = await loadAnalysisDataset(request, datasetId)
  if (loaded instanceof NextResponse) return loaded
  const { dataset, config, userRoot } = loaded
  const splits = loadCocoSplits(dataset as unknown as MergeRow, userRoot)
  const fingerprint = splitFingerprint(splits)
  const items = buildSimilarityItems(splits)
  const dir = similarityCacheDir(config.userDatabasePath!, datasetId)
  return { loaded, splits, fingerprint, items, dir }
}

/** POST {datasetId, method:'phash'|'cnn', force?} — start (or reuse) a similarity task. */
export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  try {
    const body = await request.json()
    const datasetId = String(body.datasetId ?? '')
    const method = body.method === 'cnn' ? 'cnn' : body.method === 'phash' ? 'phash' : null
    const force = Boolean(body.force)
    if (!datasetId || !method) {
      return NextResponse.json({ success: false, error: 'datasetId and method (phash|cnn) are required.' }, { status: 400 })
    }
    const prep = await prepare(request, datasetId, method)
    if (prep instanceof NextResponse) return prep
    const { loaded, fingerprint, items, dir } = prep
    const key = taskKey(datasetId, method)

    const existing = similarityTasks.get(key)
    if (existing?.status === 'running' && !force) {
      return NextResponse.json({ success: true, data: { status: 'running', processed: existing.processed, total: existing.total, cached: false } })
    }

    if (!force) {
      const cached = taskFromCache(datasetId, method, dir, fingerprint, items)
      if (cached) {
        similarityTasks.set(key, cached)
        const data = await resultPayload(cached, datasetId, method, clampThreshold(method, null), true)
        return NextResponse.json({ success: true, data })
      }
    }
    // A recompute invalidates memoized groupings for every threshold.
    invalidateGroupMemo(datasetId, method)

    if (method === 'cnn') {
      const python = resolveTorchPython(loaded.config as never, resolvePythonPath)
      if (!python) {
        return NextResponse.json({ success: false, error: 'Configure a PyTorch Python environment (Settings → frameworkPythonMappings, e.g. TorchDet) to use CNN similarity.' }, { status: 400 })
      }
      const torchPath = (loaded.config as { torchPath?: string | null }).torchPath
      if (!torchPath) {
        return NextResponse.json({ success: false, error: 'torchPath is not configured in Settings.' }, { status: 400 })
      }
      const task: SimilarityTask = { status: 'running', processed: 0, total: items.length, startedAt: Date.now(), method, cached: false, failed: [] }
      similarityTasks.set(key, task)
      runCnnTask(task, items, dir, fingerprint, python, torchPath).catch(error => {
        task.status = 'error'
        task.error = error instanceof Error ? error.message : String(error)
      })
      return NextResponse.json({ success: true, data: { status: 'running', processed: 0, total: items.length, cached: false } })
    }

    const task: SimilarityTask = { status: 'running', processed: 0, total: items.length, startedAt: Date.now(), method, cached: false, failed: [] }
    similarityTasks.set(key, task)
    runPhashTask(task, items, dir, fingerprint).catch(error => {
      task.status = 'error'
      task.error = error instanceof Error ? error.message : String(error)
    })
    return NextResponse.json({ success: true, data: { status: 'running', processed: 0, total: items.length, cached: false } })
  } catch (error) {
    console.error('similarity task failed:', error)
    return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Failed to start similarity analysis.' }, { status: 500 })
  }
}

/** GET ?datasetId&method&threshold — task status, plus groups when done. */
export async function GET(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  try {
    const { searchParams } = new URL(request.url)
    const datasetId = searchParams.get('datasetId') ?? ''
    const method = searchParams.get('method') === 'cnn' ? 'cnn' : 'phash'
    const threshold = clampThreshold(method, searchParams.get('threshold'))
    const annotationAware = searchParams.get('annotationAware') !== 'false'
    if (!datasetId) return NextResponse.json({ success: false, error: 'datasetId is required.' }, { status: 400 })

    const key = taskKey(datasetId, method)
    let task = similarityTasks.get(key)
    if (!task || task.status === 'error') {
      // Cold task (e.g. after a restart): try the on-disk cache.
      const prep = await prepare(request, datasetId, method)
      if (prep instanceof NextResponse) return prep
      const cached = taskFromCache(datasetId, method, prep.dir, prep.fingerprint, prep.items)
      if (cached) {
        task = cached
        similarityTasks.set(key, task)
      } else if (!task) {
        return NextResponse.json({ success: true, data: { status: 'idle', processed: 0, total: prep.items.length, cached: false } })
      }
    } else {
      // Auth still applies to a warm task.
      const loaded = await loadAnalysisDataset(request, datasetId)
      if (loaded instanceof NextResponse) return loaded
    }
    // A task cached in memory from before items carried `boxes` (e.g. a dev
    // reload preserving globalThis) needs them rebuilt for annotation-aware
    // matching.
    if (annotationAware && task!.items?.length && task!.items[0].boxes === undefined) {
      const prep = await prepare(request, datasetId, method)
      if (prep instanceof NextResponse) return prep
      task!.items = prep.items
    }
    const data = await resultPayload(task!, datasetId, method, threshold, annotationAware)
    return NextResponse.json({ success: true, data })
  } catch (error) {
    console.error('similarity status failed:', error)
    return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Failed to read similarity status.' }, { status: 500 })
  }
}
