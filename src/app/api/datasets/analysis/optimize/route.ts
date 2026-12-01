import { NextRequest, NextResponse } from 'next/server'
import { requireAdmin } from '@/lib/auth'
import path from 'path'
import fs from 'fs'
import fsp from 'fs/promises'
import { randomUUID } from 'crypto'
import sharp from 'sharp'
import { db } from '@/lib/db'
import { logActivity } from '@/lib/activity-log'
import { loadCocoSplits } from '@/lib/dataset-analysis'
import type { MergeRow } from '@/lib/dataset-merge'
import { folderSize } from '@/lib/dataset-merge'
import { toSafeSlug } from '@/lib/safe-path'
import { loadAnalysisDataset } from '@/app/api/datasets/analysis/route'
import { similarityCacheDir } from '@/lib/dataset-similarity'
import {
  optimizeOptionsSchema, planOptimization, executeOptimization, renderSynthetic,
  mulberrySeedOf, type OptimizeOptions,
} from '@/lib/dataset-optimize'

export const runtime = 'nodejs'
export const maxDuration = 300

interface OptimizeTask {
  status: 'running' | 'done' | 'error'
  processed: number; total: number
  error?: string; startedAt: number
  dataset?: { id: string; name: string }
  summary?: unknown
}
const store = globalThis as unknown as { __autotrainOptimize?: Map<string, OptimizeTask> }
store.__autotrainOptimize ??= new Map()
const tasks = store.__autotrainOptimize

function parseOptions(raw: unknown): OptimizeOptions | NextResponse {
  const parsed = optimizeOptionsSchema.safeParse(raw)
  if (!parsed.success) {
    return NextResponse.json({ success: false, error: `Invalid options: ${parsed.error.issues.map(i => `${i.path.join('.')} ${i.message}`).join('; ')}` }, { status: 400 })
  }
  return parsed.data
}

/** Shape the plan for the preview response (per-class summary + counts only). */
function planPreview(plan: ReturnType<typeof planOptimization>) {
  const removedByReason: Record<string, number> = {}
  for (const r of plan.removed) removedByReason[r.reason] = (removedByReason[r.reason] ?? 0) + 1
  return {
    summary: plan.summary,
    totals: plan.totals,
    removedByReason,
    removedCount: plan.removed.length,
    syntheticCount: plan.synthetic.length,
    syntheticByKind: {
      oversample: plan.synthetic.filter(s => s.kind === 'oversample').length,
      copypaste: plan.synthetic.filter(s => s.kind === 'copypaste').length,
    },
    warnings: plan.warnings,
  }
}

/** POST {action:'preview'|'sample'|'create', datasetId, name?, options} */
export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  try {
    const body = await request.json()
    const action = ['preview', 'sample', 'create'].includes(body.action) ? body.action : 'preview'
    const datasetId = String(body.datasetId ?? '')
    if (!datasetId) return NextResponse.json({ success: false, error: 'datasetId is required.' }, { status: 400 })
    const options = parseOptions(body.options)
    if (options instanceof NextResponse) return options

    const loaded = await loadAnalysisDataset(request, datasetId)
    if (loaded instanceof NextResponse) return loaded
    const { auth, dataset, config, userRoot } = loaded
    const splits = loadCocoSplits(dataset as unknown as MergeRow, userRoot)
    const plan = planOptimization(splits.train.doc, splits.val?.doc ?? null, options)

    if (action === 'preview') {
      return NextResponse.json({ success: true, data: planPreview(plan) })
    }

    if (action === 'sample') {
      const preferred = [...plan.synthetic].sort((a, b) => (a.kind === b.kind ? 0 : a.kind === 'copypaste' ? -1 : 1)).slice(0, 4)
      if (!preferred.length) {
        return NextResponse.json({ success: false, error: 'The plan produces no synthetic images — enable oversample or copy-paste.' }, { status: 400 })
      }
      const dir = path.join(similarityCacheDir(config.userDatabasePath!, datasetId), 'samples')
      await fsp.mkdir(dir, { recursive: true })
      // Overwrite previous samples.
      for (const f of await fsp.readdir(dir).catch(() => [] as string[])) await fsp.rm(path.join(dir, f), { force: true })
      const rand = mulberrySeedOf(options.seed)
      const imageById = new Map(splits.train.doc.images.map(im => [im.id, im]))
      const sourceFileOf = (id: number) => {
        const im = imageById.get(id)
        return im ? path.join(splits.train.imageDir, im.file_name) : null
      }
      const samples: { path: string; kind: string; boxes: { x: number; y: number; w: number; h: number; c: number }[]; width: number; height: number }[] = []
      for (const s of preferred) {
        const srcImage = imageById.get(s.sourceImageId)
        if (!srcImage) continue
        const { img, outW, outH } = await renderSynthetic(
          s, path.join(splits.train.imageDir, srcImage.file_name), srcImage.width ?? 0, srcImage.height ?? 0,
          sourceFileOf, rand, options,
        )
        const out = path.join(dir, `${randomUUID().slice(0, 8)}.jpg`)
        await fsp.writeFile(out, await img.jpeg({ quality: 90 }).toBuffer())
        samples.push({
          path: out, kind: s.kind,
          boxes: s.newAnnotations.map(a => ({ x: a.bbox[0], y: a.bbox[1], w: a.bbox[2], h: a.bbox[3], c: a.category_id })),
          width: outW, height: outH,
        })
      }
      return NextResponse.json({ success: true, data: { samples } })
    }

    // ---- create
    const name = String(body.name ?? '').trim()
    if (!name || name.length > 100 || /[\\/\x00-\x1f]/.test(name) || name.includes('..')) {
      return NextResponse.json({ success: false, error: 'Invalid name: required, 1–100 chars, no path separators or control characters.' }, { status: 400 })
    }
    const owner = await db.user.findUnique({ where: { id: dataset.userId! }, select: { id: true, username: true, maxStorageQuota: true } })
    if (!owner) return NextResponse.json({ success: false, error: 'Dataset owner not found.' }, { status: 400 })
    const nameTaken = !!(await db.dataset.findFirst({ where: { name, userId: owner.id }, select: { id: true } }))
    if (nameTaken) return NextResponse.json({ success: false, error: 'A dataset with this name already exists.' }, { status: 400 })
    const targetDir = path.join(userRoot, 'COCO', toSafeSlug(name, 'dataset'))
    if (fs.existsSync(targetDir)) {
      return NextResponse.json({ success: false, error: 'The target directory already exists; choose another name.' }, { status: 400 })
    }

    // Quota estimate: kept images + synthetic count × avg source image bytes.
    const keptById = new Map(splits.train.doc.images.filter(im => plan.keptTrainIds.includes(im.id)).map(im => [im.id, im.file_name]))
    let keptBytes = 0
    for (const im of splits.train.doc.images) {
      if (!keptById.has(im.id)) continue
      keptBytes += fs.statSync(path.join(splits.train.imageDir, im.file_name)).size
    }
    const avg = splits.train.doc.images.length ? keptBytes / Math.max(1, keptById.size) : 0
    const estimate = Math.ceil(keptBytes + plan.synthetic.length * avg)
    if (await folderSize(userRoot) + estimate > Number(owner.maxStorageQuota)) {
      return NextResponse.json({ success: false, error: 'Storage quota exceeded by this optimization.' }, { status: 403 })
    }

    const running = [...tasks.entries()].find(([key, t]) => key.startsWith(`${datasetId}:`) && t.status === 'running')
    if (running) return NextResponse.json({ success: true, data: { taskId: running[0], status: 'running' } })

    const taskId = `${datasetId}:${randomUUID().slice(0, 8)}`
    const task: OptimizeTask = { status: 'running', processed: 0, total: 1, startedAt: Date.now() }
    tasks.set(taskId, task)

    ;(async () => {
      try {
        const result = await executeOptimization({
          plan, splits, targetDir,
          sourceDataset: { id: dataset.id, name: dataset.name },
          onProgress: (done, total) => { task.processed = done; task.total = total },
        })
        try {
          const created = await db.dataset.create({
            data: {
              name, description: `Optimized from ${dataset.name}: ${plan.removed.length} removed, ${plan.synthetic.length} synthetic (seed ${options.seed}). See optimize-report.json.`,
              projectId: dataset.projectId, userId: owner.id, format: 'COCO',
              datasetDir: targetDir, trainImagePath: 'data/train', trainAnnoPath: 'data/annotations/instance_train.json',
              evalImagePath: 'data/val', evalAnnoPath: 'data/annotations/instance_val.json',
              numClasses: result.columns.numClasses, numAnnotations: result.columns.numAnnotations,
              numTrainImages: result.columns.numTrainImages, numEvalImages: result.columns.numEvalImages,
              classStats: result.columns.classStats, yamlConfig: result.columns.yamlConfig,
            },
          })
          await logActivity(auth.userId, {
            action: 'import_dataset', entityType: 'dataset', entityId: created.id, entityName: name,
            details: { optimizedFrom: datasetId, seed: options.seed, totals: result.report.totals },
          })
          task.dataset = { id: created.id, name }
          task.summary = planPreview(plan)
          task.status = 'done'
        } catch (error) {
          await fsp.rm(targetDir, { recursive: true, force: true }).catch(() => {})
          throw error
        }
      } catch (error) {
        task.status = 'error'
        task.error = error instanceof Error ? error.message : String(error)
      }
    })()

    return NextResponse.json({ success: true, data: { taskId, status: 'running' } })
  } catch (error) {
    console.error('dataset optimize failed:', error)
    return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Failed to optimize dataset.' }, { status: 500 })
  }
}

/** GET ?taskId — optimize task status. */
export async function GET(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const taskId = new URL(request.url).searchParams.get('taskId') ?? ''
  const task = tasks.get(taskId)
  if (!task) return NextResponse.json({ success: false, error: 'Task not found.' }, { status: 404 })
  return NextResponse.json({ success: true, data: task })
}
