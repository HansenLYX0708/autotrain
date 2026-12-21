import { NextRequest, NextResponse } from 'next/server'
import { requireAdmin } from '@/lib/auth'
import { engineeringAccess } from '@/lib/engineering-access'
import { db } from '@/lib/db'
import { projectsDir } from '@/lib/annotation-store'
import { importReview } from '@/lib/engineering-review'

export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const access = await engineeringAccess('review')
  if (access instanceof NextResponse) return access
  if (request.headers.get('origin') !== `${request.nextUrl.protocol}//${request.headers.get('host')}` ||
      request.headers.get('x-review-import') !== 'confirm') {
    return NextResponse.json({ error: 'Confirm import in Autotrain' }, { status: 403 })
  }
  const size = Number(request.headers.get('content-length'))
  if (!size || size > 513 * 1024 ** 2) return NextResponse.json({ error: 'Invalid size' }, { status: 413 })
  const [owner, config] = await Promise.all([
    db.user.findUnique({ where: { id: auth.userId }, select: { username: true } }),
    db.systemConfig.findFirst({ select: { userDatabasePath: true } }),
  ])
  if (!owner || !config?.userDatabasePath) return NextResponse.json({ error: 'Configure user storage first' }, { status: 409 })
  try {
    const data = await importReview(await request.formData(), projectsDir(auth.userId), config.userDatabasePath, owner.username)
    return NextResponse.json({ success: true, data })
  } catch (error) {
    const duplicate = (error as NodeJS.ErrnoException).code === 'EEXIST'
    return NextResponse.json({ error: duplicate ? 'Already imported or reserved' : 'Check labels, images and storage' },
      { status: duplicate ? 409 : 422 })
  }
}
