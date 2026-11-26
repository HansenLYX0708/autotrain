import { NextRequest, NextResponse } from 'next/server'
import { createReadStream, existsSync } from 'fs'
import path from 'path'
import { Readable } from 'stream'
import { requireAdmin } from '@/lib/auth'
import { db } from '@/lib/db'
import { isInside } from '@/lib/safe-path'
import {
  projectsDir, readAnnotationSet, resolveAnnotationImagesRoot, validId,
} from '@/lib/annotation-store'

export const runtime = 'nodejs'

const CONTENT_TYPES: Record<string, string> = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
}

/**
 * GET /api/annotation/projects/[id]/images
 *   → { success, data: { imagesRoot, names } } — which of the project's image
 *     names exist under the linked server image root.
 * GET /api/annotation/projects/[id]/images?name=<image.name>
 *   → the image bytes (admin only, confined to the owner's annotation root).
 */
export async function GET(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const { id } = await params
  if (!validId(id)) {
    return NextResponse.json({ success: false, error: 'Invalid project ID' }, { status: 400 })
  }
  try {
    const { project, meta } = await readAnnotationSet(projectsDir(auth.userId), id)
    const [user, systemConfig] = await Promise.all([
      db.user.findUnique({ where: { id: auth.userId }, select: { username: true } }),
      db.systemConfig.findFirst(),
    ])
    const userDatabasePath = (systemConfig as any)?.userDatabasePath as string | undefined
    const imagesRoot = user?.username
      ? resolveAnnotationImagesRoot(userDatabasePath, user.username, meta.imageFolder)
      : undefined
    if (!meta.imageFolder || !imagesRoot) {
      return NextResponse.json({ success: false, error: 'No server image folder linked to this set' }, { status: 404 })
    }

    const name = request.nextUrl.searchParams.get('name')
    if (name === null) {
      const names = project.images
        .map(image => image.name)
        .filter(n => {
          const file = path.resolve(imagesRoot, n)
          return isInside(imagesRoot, file) && existsSync(file)
        })
      return NextResponse.json({ success: true, data: { imagesRoot, names } })
    }

    // The name must be one of the project's own image names — never serve an
    // arbitrary path under the root.
    if (!project.images.some(image => image.name === name)) {
      return NextResponse.json({ success: false, error: 'Unknown image name' }, { status: 404 })
    }
    const file = path.resolve(imagesRoot, name)
    if (!isInside(imagesRoot, file) || !existsSync(file)) {
      return NextResponse.json({ success: false, error: 'Image file not found' }, { status: 404 })
    }
    const stream = Readable.toWeb(createReadStream(file)) as ReadableStream
    return new NextResponse(stream, {
      headers: {
        'Content-Type': CONTENT_TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream',
        'Cache-Control': 'private, max-age=60',
      },
    })
  } catch (error) {
    const missing = (error as NodeJS.ErrnoException).code === 'ENOENT'
    return NextResponse.json(
      { success: false, error: missing ? 'Project not found' : 'Could not read annotation images' },
      { status: missing ? 404 : 500 },
    )
  }
}
