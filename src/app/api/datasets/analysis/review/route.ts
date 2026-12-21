import { createHash, randomUUID } from 'crypto'
import fs from 'fs'
import path from 'path'
import { NextRequest, NextResponse } from 'next/server'
import { loadAnalysisDataset } from '../route'
import { loadCocoSplits } from '@/lib/dataset-analysis'
import { datasetRoot, type MergeRow } from '@/lib/dataset-merge'
import { applyReview, reviewBox, reviewPageSize, reviewPatch, type ReviewImage } from '@/lib/dataset-review'
import { isInside, resolveWithin } from '@/lib/safe-path'

function fail(error: string, status = 400) {
  return NextResponse.json({ success: false, error }, { status })
}

async function review(request: NextRequest) {
  const params = request.nextUrl.searchParams
  const loaded = await loadAnalysisDataset(request, params.get('datasetId') ?? '')
  if (loaded instanceof NextResponse) return loaded
  const split = params.get('split')
  if (split !== 'train' && split !== 'val') return fail('Invalid split.')
  const dataset = loaded.dataset as unknown as MergeRow
  try {
    const root = fs.realpathSync(datasetRoot(loaded.userRoot, dataset))
    const source = loadCocoSplits(dataset, loaded.userRoot)[split]
    if (!source) return fail('Split not found.', 404)
    const { doc, imageDir } = source
    const file = fs.realpathSync(source.annoPath)
    if (!isInside(root, file) || path.extname(file).toLowerCase() !== '.json') {
      return fail('Review requires an annotation JSON inside the dataset.', 403)
    }
    const version = createHash('sha256').update(JSON.stringify(doc)).digest('hex')
    if (request.method === 'PATCH') {
      const body = reviewPatch.safeParse(await request.json().catch(() => null))
      if (!body.success) return fail('Invalid review edits.')
      if (body.data.version !== version) return fail('Annotations changed. Reload Review before editing.', 409)
      try { applyReview(doc, body.data) } catch (e) {
        return fail(e instanceof Error ? e.message : 'Invalid edits.')
      }
      const temp = `${file}.${randomUUID()}.tmp`
      const backup = `${file}.review.bak`
      try {
        fs.writeFileSync(temp, JSON.stringify(doc), { flag: 'wx' })
        if (!fs.existsSync(backup)) fs.copyFileSync(file, backup, fs.constants.COPYFILE_EXCL)
        fs.renameSync(temp, file)
      } finally {
        if (fs.existsSync(temp)) fs.unlinkSync(temp)
      }
      return NextResponse.json({ success: true })
    }

    const filter = params.get('category') ?? 'all'
    const search = (params.get('q') ?? '').trim().toLowerCase()
    const ids = new Set<number>()
    for (const a of doc.annotations) {
      if (filter === 'empty' || String(a.category_id) === filter) ids.add(a.image_id)
    }
    const matches = doc.images.filter(i => i.file_name.toLowerCase().includes(search) &&
      (filter === 'all' || (filter === 'empty' ? !ids.has(i.id) : ids.has(i.id))))
    const pages = Math.max(1, Math.ceil(matches.length / reviewPageSize))
    const page = Math.min(pages, Math.max(1, Math.floor(Number(params.get('page'))) || 1))
    const images: ReviewImage[] = matches.slice((page - 1) * reviewPageSize, page * reviewPageSize).map(i => ({
      id: i.id, file_name: i.file_name, width: i.width, height: i.height,
      path: resolveWithin(imageDir, i.file_name) ?? '', boxes: [],
    }))
    const byId = new Map(images.map(i => [i.id, i]))
    doc.annotations.forEach((a, index) => byId.get(a.image_id)?.boxes.push(reviewBox(a, index)))
    return NextResponse.json({ success: true, data: { version, images, total: matches.length, page, pages } })
  } catch (e) {
    return fail(e instanceof Error ? e.message : 'Review failed.', 500)
  }
}

export { review as GET, review as PATCH }
