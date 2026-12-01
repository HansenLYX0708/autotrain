import { NextRequest, NextResponse } from 'next/server'
import { mkdir } from 'fs/promises'
import { requireAdmin } from '@/lib/auth'
import { db } from '@/lib/db'
import {
  listAnnotationSets, listMaskNames, parseAnyProject, projectsDir, readAnnotationSet,
  resolveAnnotationImagesRoot, saveAnnotationSet, validId,
} from '@/lib/annotation-store'

/** imagesRoot needs the owner's username + the shared storage root. */
async function imagesRootResolver(userId: string) {
  const [user, systemConfig] = await Promise.all([
    db.user.findUnique({ where: { id: userId }, select: { username: true } }),
    db.systemConfig.findFirst(),
  ])
  const userDatabasePath = (systemConfig as any)?.userDatabasePath as string | undefined
  const username = user?.username
  return (imageFolder?: string) =>
    username ? resolveAnnotationImagesRoot(userDatabasePath, username, imageFolder) : undefined
}

export async function GET(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const root = projectsDir(auth.userId)
  const params = request.nextUrl.searchParams
  const id = params.get('id')
  if (id && !validId(id)) return NextResponse.json({ success: false, error: 'Invalid project ID' }, { status: 400 })
  try {
    if (id) {
      // Single-project fetch works for archived sets too (the editor can reopen them).
      const { project, meta } = await readAnnotationSet(root, id)
      const resolve = await imagesRootResolver(auth.userId)
      return NextResponse.json({
        success: true, data: project,
        meta: {
          imageFolder: meta.imageFolder, imagesRoot: resolve(meta.imageFolder),
          ...(project.format === 'autotrain-segmentation'
            ? { maskNames: [...await listMaskNames(root, project)] } : {}),
        },
      })
    }
    const statusParam = params.get('status')
    const status = statusParam === 'archived' || statusParam === 'all' ? statusParam : 'active'
    const data = await listAnnotationSets(auth.userId, { status, q: params.get('q') ?? undefined }, await imagesRootResolver(auth.userId))
    return NextResponse.json({ success: true, data })
  } catch (error) {
    const missing = (error as NodeJS.ErrnoException).code === 'ENOENT'
    return NextResponse.json({ success: false, error: missing ? 'Project not found' : 'Could not read annotation projects' }, { status: missing ? 404 : 500 })
  }
}

export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  let raw: unknown
  try {
    const text = await request.text()
    if (Buffer.byteLength(text, 'utf8') > 20 * 1024 * 1024) return NextResponse.json({ success: false, error: 'Project exceeds 20 MB' }, { status: 413 })
    raw = JSON.parse(text)
  } catch {
    return NextResponse.json({ success: false, error: 'Invalid JSON' }, { status: 400 })
  }
  let parsed: ReturnType<typeof parseAnyProject>
  try {
    parsed = parseAnyProject(raw)
  } catch (error) {
    const message = error instanceof Error && 'issues' in error
      ? (error as { issues: { message: string }[] }).issues[0]?.message
      : error instanceof Error ? error.message : 'Invalid annotation project'
    return NextResponse.json({ success: false, error: message }, { status: 400 })
  }
  const root = projectsDir(auth.userId)
  try {
    await mkdir(root, { recursive: true })
    // Every save marks the set active and restarts the auto-archive countdown.
    await saveAnnotationSet(root, parsed)
    return NextResponse.json({ success: true, data: { id: parsed.id } })
  } catch {
    return NextResponse.json({ success: false, error: 'Could not save annotation project' }, { status: 500 })
  }
}
