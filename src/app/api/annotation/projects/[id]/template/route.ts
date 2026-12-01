import { NextRequest, NextResponse } from 'next/server'
import fs from 'fs/promises'
import { z } from 'zod'
import { requireAdmin } from '@/lib/auth'
import { listMaskNames, maskPath, projectsDir, readAnnotationSet, saveAnnotationSet, validId, writeMaskAtomic } from '@/lib/annotation-store'
import { decodePng } from '@/lib/paletted-png'
import { IGNORE_INDEX, remapLabels, segProjectSchema } from '@/lib/segmentation-annotations'

export const runtime = 'nodejs'
export const maxDuration = 300

const bodySchema = z.object({
  classes: z.array(z.string()).min(2).max(255),
  /** old id -> new id, 256 entries (255 always maps to 255). */
  remap: z.array(z.number().int().min(0).max(255)).length(256),
})

/**
 * Apply a class-template change to a segmentation set: rewrite every stored
 * mask through `remap` (deleted classes collapse to 0 or 255), then save the
 * new class list. Pure renames/appends can pass the identity remap — masks
 * are untouched by reordering only if the remap says so.
 */
export async function POST(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  if (!validId(id)) return NextResponse.json({ success: false, error: 'Invalid project ID' }, { status: 400 })
  const parsed = bodySchema.safeParse(await request.json().catch(() => null))
  if (!parsed.success) return NextResponse.json({ success: false, error: parsed.error.issues[0]?.message }, { status: 400 })

  const dir = projectsDir(auth.userId)
  let stored: Awaited<ReturnType<typeof readAnnotationSet>>
  try {
    stored = await readAnnotationSet(dir, id)
  } catch {
    return NextResponse.json({ success: false, error: 'Project not found' }, { status: 404 })
  }
  if (stored.project.format !== 'autotrain-segmentation') {
    return NextResponse.json({ success: false, error: 'Not a segmentation annotation set' }, { status: 400 })
  }
  let project: typeof stored.project
  try {
    project = segProjectSchema.parse({ ...stored.project, classes: parsed.data.classes })
  } catch (error) {
    const message = error instanceof z.ZodError ? error.issues[0]?.message : 'Invalid class list'
    return NextResponse.json({ success: false, error: message }, { status: 400 })
  }

  const remap = Uint8Array.from(parsed.data.remap)
  if (remap[255] !== IGNORE_INDEX) {
    return NextResponse.json({ success: false, error: 'remap[255] must be 255 (the ignore index)' }, { status: 400 })
  }
  const outOfRange = [...remap.entries()].filter(([i, v]) => i !== IGNORE_INDEX && v !== IGNORE_INDEX && v >= project.classes.length).map(([i]) => i)
  if (outOfRange.length) {
    return NextResponse.json({ success: false, error: `remap for class id(s) ${outOfRange.slice(0, 10).join(', ')} points outside 0..${project.classes.length - 1}` }, { status: 400 })
  }
  try {
    for (const name of await listMaskNames(dir, project)) {
      const file = maskPath(dir, id, name)
      const decoded = decodePng(await fs.readFile(file))
      if (decoded.kind !== 'indexed') throw new Error(`${name}: stored mask is not indexed`)
      await writeMaskAtomic(file, decoded.width, decoded.height, remapLabels(decoded.data, remap), project.classes.length)
    }
    await saveAnnotationSet(dir, project)
    return NextResponse.json({ success: true, data: project })
  } catch (error) {
    return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Could not remap masks' }, { status: 500 })
  }
}
