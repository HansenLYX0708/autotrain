import { randomUUID } from 'node:crypto'
import { readFile, rename, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { NextResponse } from 'next/server'
import { z } from 'zod'

export const accessSchema = z.object({
  enabled: z.boolean(),
  inventory: z.boolean(),
  // null follows the worker's own project list; [] shares no dataset paths.
  datasetProjects: z.array(z.string().min(1).max(256)).max(500).nullable(),
  catalog: z.boolean(),
  review: z.boolean(),
  training: z.boolean(),
}).strict()
export type EngineeringAccess = z.infer<typeof accessSchema>

function policyFile() {
  const url = process.env.DATABASE_URL
  if (!url?.startsWith('file:')) throw new Error('SQLite configuration required')
  const file = url.slice(5).split('?')[0]
  if (!file) throw new Error('SQLite path required')
  return path.resolve(process.cwd(), 'prisma', file) + '.engineering-access.json'
}

export async function readAccess(): Promise<EngineeringAccess> {
  try {
    return accessSchema.parse(JSON.parse(await readFile(policyFile(), 'utf8')))
  } catch (error) {
    // Preserve existing role checks and local approvals until the first admin change.
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
    return { enabled: true, inventory: true, datasetProjects: null, catalog: true, review: true, training: true }
  }
}

export async function saveAccess(policy: EngineeringAccess) {
  const file = policyFile()
  const temp = `${file}.${randomUUID()}.tmp`
  await writeFile(temp, JSON.stringify(policy), { flag: 'wx', mode: 0o600 })
  await rename(temp, file)
}

export async function engineeringAccess(scope: 'inventory' | 'catalog' | 'review' | 'training') {
  try {
    const policy = await readAccess()
    if (policy.enabled && policy[scope] && (scope !== 'training' || policy.catalog)) return policy
    return NextResponse.json({ success: false, error: 'Engineering Center access disabled by administrator' }, { status: 403 })
  } catch {
    return NextResponse.json({ success: false, error: 'Engineering Center policy unavailable' }, { status: 503 })
  }
}

export function isEngineeringJob(name: unknown) {
  return typeof name === 'string' && /^cycle_[a-f0-9]{32}_([1-9]|10)(_eval)?$/.test(name)
}
