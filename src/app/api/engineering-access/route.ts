import { NextRequest, NextResponse } from 'next/server'
import { requireAdmin } from '@/lib/auth'
import { db } from '@/lib/db'
import { accessSchema, readAccess, saveAccess } from '@/lib/engineering-access'

const headers = { 'Cache-Control': 'private, no-store' }

export async function GET(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  try {
    const [policy, projects] = await Promise.all([
      readAccess(), db.project.findMany({ select: { id: true, name: true }, orderBy: { name: 'asc' } }),
    ])
    return NextResponse.json({ success: true, data: { policy, projects } }, { headers })
  } catch {
    return NextResponse.json({ success: false, error: 'Cannot read access policy' }, { status: 503 })
  }
}

export async function PUT(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  if (request.headers.get('origin') !== `${request.nextUrl.protocol}//${request.headers.get('host')}`) {
    return NextResponse.json({ success: false, error: 'Same origin required' }, { status: 403 })
  }
  const input = accessSchema.safeParse(await request.json().catch(() => null))
  if (!input.success) return NextResponse.json({ success: false, error: 'Invalid policy' }, { status: 400 })
  try {
    await saveAccess(input.data)
    return NextResponse.json({ success: true, data: input.data }, { headers })
  } catch {
    return NextResponse.json({ success: false, error: 'Cannot save access policy' }, { status: 503 })
  }
}
