import { NextRequest, NextResponse } from 'next/server'
import fs from 'fs/promises'
import sharp from 'sharp'
import { requireAdmin } from '@/lib/auth'
import { maskPath, projectsDir, readAnnotationSet, saveAnnotationSet, validId } from '@/lib/annotation-store'
import { masksFromDecoded, masksFromPng } from '@/lib/paletted-png'
import { IGNORE_INDEX, type SegProject } from '@/lib/segmentation-annotations'
import { writeMaskAtomic } from '@/lib/annotation-store'

export const runtime = 'nodejs'
export const maxDuration = 300

/**
 * POST multipart: `files[]` mask images + `names` (JSON array of project image
 * names, matched client-side by stem like annotate.py index_masks_by_stem) +
 * `overwrite` ('1'/'0') + optional `sourceClasses` (JSON string[] of the
 * source template — ids are remapped BY NAME onto the project classes).
 * Returns { imported, skipped, rejected } (napari report wording).
 */
export async function POST(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  if (!validId(id)) return NextResponse.json({ success: false, error: 'Invalid project ID' }, { status: 400 })
  const dir = projectsDir(auth.userId)

  let form: FormData
  try {
    form = await request.formData()
  } catch {
    return NextResponse.json({ success: false, error: 'Expected multipart form data' }, { status: 400 })
  }
  const files = form.getAll('files').filter((v): v is File => v instanceof File)
  let names: string[]
  let sourceClasses: string[] | null = null
  try {
    names = JSON.parse(String(form.get('names') ?? '[]'))
    if (!Array.isArray(names) || names.some(v => typeof v !== 'string')) throw new Error()
    const raw = form.get('sourceClasses')
    if (raw !== null && raw !== '') {
      sourceClasses = JSON.parse(String(raw))
      if (!Array.isArray(sourceClasses) || sourceClasses.some(v => typeof v !== 'string')) throw new Error()
    }
  } catch {
    return NextResponse.json({ success: false, error: 'names/sourceClasses must be JSON string arrays' }, { status: 400 })
  }
  const overwrite = String(form.get('overwrite') ?? '0') === '1'
  if (files.length !== names.length) {
    return NextResponse.json({ success: false, error: 'Each uploaded mask needs a target image name' }, { status: 400 })
  }

  let project: SegProject
  try {
    const stored = await readAnnotationSet(dir, id)
    if (stored.project.format !== 'autotrain-segmentation') throw new Error('not seg')
    project = stored.project
  } catch {
    return NextResponse.json({ success: false, error: 'Segmentation set not found' }, { status: 404 })
  }

  const numClasses = project.classes.length
  const imported: string[] = []
  const skipped: string[] = []
  const rejected: string[] = []
  const touched = new Map<string, { reviewed: boolean; source: 'imported' }>()

  for (const [index, file] of files.entries()) {
    const name = names[index]
    const image = project.images.find(i => i.name === name)
    if (!image) { rejected.push(`${file.name}: unknown image ${name}`); continue }
    const target = maskPath(dir, id, name)
    if (!overwrite && await fs.stat(target).then(() => true, () => false)) {
      skipped.push(`${name} (already annotated)`)
      continue
    }
    try {
      const buf = Buffer.from(await file.arrayBuffer())
      let labels: Uint8Array
      let note: string
      if (/\.png$/i.test(file.name)) {
        const decoded = masksFromPng(buf, sourceClasses ? sourceClasses.length : numClasses)
        if (decoded.width !== image.width || decoded.height !== image.height) {
          throw new Error(`mask is ${decoded.width}x${decoded.height} but the image is ${image.width}x${image.height}`)
        }
        labels = decoded.labels
        note = decoded.note
      } else {
        // Non-PNG uploads go through sharp (jpg/bmp/webp) then palette snapping.
        const { data, info } = await sharp(buf).ensureAlpha().raw().toBuffer({ resolveWithObject: true })
        if (info.width !== image.width || info.height !== image.height) {
          throw new Error(`mask is ${info.width}x${info.height} but the image is ${image.width}x${image.height}`)
        }
        const rgb = new Uint8Array(info.width * info.height * 3)
        for (let i = 0, j = 0; j < rgb.length; i += 4, j += 3) { rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2] }
        const snapped = masksFromDecoded({ width: info.width, height: info.height, kind: 'rgb', data: rgb }, sourceClasses ? sourceClasses.length : numClasses)
        labels = snapped.labels
        note = snapped.note
      }
      if (sourceClasses) {
        // Remap source ids onto the project template by class name.
        const remap = new Uint8Array(256)
        const missing = new Set<number>()
        for (let oldId = 0; oldId < 256; oldId++) {
          if (oldId === IGNORE_INDEX) { remap[oldId] = IGNORE_INDEX; continue }
          const targetId = oldId < sourceClasses.length ? project.classes.indexOf(sourceClasses[oldId]) : -1
          if (targetId >= 0) remap[oldId] = targetId
          else { remap[oldId] = 0; missing.add(oldId) }
        }
        const used = new Set<number>()
        for (let i = 0; i < labels.length; i++) used.add(labels[i])
        const bad = [...used].filter(v => missing.has(v))
        if (bad.length) throw new Error(`class names ${bad.map(v => sourceClasses[v] ?? v).join(', ')} are not in the project template`)
        const remapped = new Uint8Array(labels.length)
        for (let i = 0; i < labels.length; i++) remapped[i] = remap[labels[i]]
        labels = remapped
        note += ', ids remapped by name'
      }
      await writeMaskAtomic(target, image.width, image.height, labels, numClasses)
      touched.set(name, { reviewed: false, source: 'imported' })
      imported.push(`${name} -> ${file.name} [${note}]`)
    } catch (error) {
      rejected.push(`${name}: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  if (touched.size) {
    project = {
      ...project,
      images: project.images.map(image => touched.has(image.name)
        ? { ...image, reviewed: false, source: 'imported' as const }
        : image),
    }
    await saveAnnotationSet(dir, project)
  }
  return NextResponse.json({ success: true, data: { imported, skipped, rejected } })
}
