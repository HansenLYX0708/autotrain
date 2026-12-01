import { NextRequest, NextResponse } from 'next/server'
import path from 'path'
import { db } from '@/lib/db'
import { requireAdmin } from '@/lib/auth'
import { frameworkMeta, isDetection } from '@/lib/frameworks'
import { loadCocoSplits, analyzeCocoSplit, compareSplits, buildRecommendations } from '@/lib/dataset-analysis'
import type { MergeRow } from '@/lib/dataset-merge'

export const runtime = 'nodejs'
export const maxDuration = 300

export interface DatasetRowForAnalysis {
  id: string; name: string; userId: string | null; format: string;
  datasetDir: string | null; trainImagePath: string | null; trainAnnoPath: string | null;
  evalImagePath: string | null; evalAnnoPath: string | null; numClasses: number;
  project: { id: string; framework: string; task: string | null };
  user?: { username: string } | null;
}

/** Fetch + authorize + format-gate a dataset for analysis routes. */
export async function loadAnalysisDataset(request: NextRequest, datasetId: string) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const dataset = await db.dataset.findUnique({
    where: { id: datasetId },
    include: { project: { select: { id: true, framework: true, task: true } }, user: { select: { username: true } } },
  })
  if (!dataset) return NextResponse.json({ success: false, error: 'Dataset not found.' }, { status: 404 })
  if (auth.role !== 'admin' && dataset.userId !== auth.userId) {
    return NextResponse.json({ success: false, error: 'You can only analyse your own datasets.' }, { status: 403 })
  }
  const format = dataset.format || frameworkMeta(dataset.project.framework).datasetFormat
  if (format !== 'COCO' || !isDetection(dataset.project.framework) || !dataset.datasetDir) {
    return NextResponse.json({ success: false, error: 'Dataset analysis currently supports COCO detection datasets only.' }, { status: 400 })
  }
  const config = await db.systemConfig.findFirst()
  if (!config?.userDatabasePath) {
    return NextResponse.json({ success: false, error: 'User storage is not configured.' }, { status: 400 })
  }
  const userRoot = path.join(config.userDatabasePath, dataset.user?.username ?? '')
  return { auth, dataset, config, userRoot }
}

/** GET /api/datasets/analysis?datasetId= — full distribution analysis of a COCO detection dataset. */
export async function GET(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  try {
    const datasetId = new URL(request.url).searchParams.get('datasetId') ?? ''
    if (!datasetId) return NextResponse.json({ success: false, error: 'datasetId is required.' }, { status: 400 })
    const loaded = await loadAnalysisDataset(request, datasetId)
    if (loaded instanceof NextResponse) return loaded
    const { dataset, userRoot } = loaded

    const { train, val } = loadCocoSplits(dataset as unknown as MergeRow, userRoot)
    const trainAnalysis = analyzeCocoSplit(train.doc, train.imageDir, train.annoPath)
    const valAnalysis = val ? analyzeCocoSplit(val.doc, val.imageDir, val.annoPath) : null
    const comparison = compareSplits(trainAnalysis, valAnalysis)
    const recommendations = buildRecommendations(trainAnalysis, valAnalysis, comparison)

    return NextResponse.json({
      success: true,
      data: {
        dataset: {
          id: dataset.id, name: dataset.name, framework: dataset.project.framework,
          format: dataset.format || frameworkMeta(dataset.project.framework).datasetFormat,
          numClasses: dataset.numClasses,
        },
        train: trainAnalysis,
        val: valAnalysis,
        comparison,
        recommendations,
      },
    })
  } catch (error) {
    console.error('dataset analysis failed:', error)
    return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Failed to analyse dataset.' }, { status: 500 })
  }
}
