import { NextRequest, NextResponse } from 'next/server'
import fs from 'fs/promises'
import { gunzipSync } from 'zlib'
import { requireAdmin } from '@/lib/auth'
import {
  maskPath, projectsDir, readAnnotationSet, setAnnotationSetStatus, validId, writeMaskAtomic,
} from '@/lib/annotation-store'
import { decodePng } from '@/lib/paletted-png'
import { IGNORE_INDEX, type SegImage, type SegProject } from '@/lib/segmentation-annotations'

export const runtime = 'nodejs'

/** Confine mask operations to the caller's own segmentation set. */
async function guard(request: NextRequest, id: string) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return { error: auth }
  if (!validId(id)) {
    return { error: NextResponse.json({ success: false, error: 'Invalid project ID' }, { status: 400 }) }
  }
  const dir = projectsDir(auth.userId)
  try {
    const { project } = await readAnnotationSet(dir, id)
    if (project.format !== 'autotrain-segmentation') {
      return { error: NextResponse.json({ success: false, error: 'Not a segmentation annotation set' }, { status: 400 }) }
    }
    return { dir, project }
  } catch {
    return { error: NextResponse.json({ success: false, error: 'Project not found' }, { status: 404 }) }
  }
}

function imageFor(project: SegProject, name: string | null): SegImage | { error: NextResponse } {
  const image = name && project.images.find(i => i.name === name)
  if (!image) {
    return { error: NextResponse.json({ success: false, error: 'Unknown image name' }, { status: 404 }) }
  }
  return image
}

// GET .../masks?name=<image.name> → raw label bytes (X-Mask-Width/Height)
export async function GET(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const access = await guard(request, id)
  if (access.error) return access.error
  const image = imageFor(access.project, request.nextUrl.searchParams.get('name'))
  if ('error' in image) return image.error
  try {
    const decoded = decodePng(await fs.readFile(maskPath(access.dir, id, image.name)))
    if (decoded.kind !== 'indexed' || decoded.width !== image.width || decoded.height !== image.height) {
      throw new Error('corrupt mask')
    }
    return new NextResponse(Buffer.from(decoded.data), {
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Mask-Width': String(decoded.width),
        'X-Mask-Height': String(decoded.height),
        'Cache-Control': 'private, no-store',
      },
    })
  } catch (error) {
    const missing = (error as NodeJS.ErrnoException).code === 'ENOENT'
    return NextResponse.json({ success: false, error: missing ? 'No mask stored for this image' : 'Stored mask is corrupt' }, { status: missing ? 404 : 500 })
  }
}

// PUT .../masks?name=<image.name> ← raw w*h label bytes (optionally gzip)
export async function PUT(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const access = await guard(request, id)
  if (access.error) return access.error
  const image = imageFor(access.project, request.nextUrl.searchParams.get('name'))
  if ('error' in image) return image.error
  let body = Buffer.from(await request.arrayBuffer())
  try {
    if (request.headers.get('x-mask-encoding') === 'gzip') body = gunzipSync(body)
  } catch {
    return NextResponse.json({ success: false, error: 'Could not decompress the mask body' }, { status: 400 })
  }
  const numClasses = access.project.classes.length
  if (body.length !== image.width * image.height) {
    return NextResponse.json({ success: false, error: `Mask has ${body.length} bytes but the image is ${image.width}×${image.height}` }, { status: 400 })
  }
  const unknown = new Set<number>()
  for (const v of body) if (v !== IGNORE_INDEX && v >= numClasses) unknown.add(v)
  if (unknown.size) {
    return NextResponse.json({ success: false, error: `refused to save: unknown class ids ${[...unknown].sort((a, b) => a - b).join(', ')}` }, { status: 400 })
  }
  try {
    await writeMaskAtomic(maskPath(access.dir, id, image.name), image.width, image.height, body, numClasses)
    // A mask write counts as activity: keep the set out of auto-archive.
    await setAnnotationSetStatus(access.dir, id, 'active')
    return NextResponse.json({ success: true, data: { name: image.name } })
  } catch {
    return NextResponse.json({ success: false, error: 'Could not save the mask' }, { status: 500 })
  }
}

// DELETE .../masks?name=<image.name> — clear the annotation
export async function DELETE(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const access = await guard(request, id)
  if (access.error) return access.error
  const image = imageFor(access.project, request.nextUrl.searchParams.get('name'))
  if ('error' in image) return image.error
  try {
    await fs.unlink(maskPath(access.dir, id, image.name))
    return NextResponse.json({ success: true, data: { name: image.name } })
  } catch (error) {
    const missing = (error as NodeJS.ErrnoException).code === 'ENOENT'
    if (missing) return NextResponse.json({ success: true, data: { name: image.name } })
    return NextResponse.json({ success: false, error: 'Could not delete the mask' }, { status: 500 })
  }
}
