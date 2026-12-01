/** Route-level permission regression checks; all database reads are stubbed. */
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { NextRequest } from 'next/server'
import { db } from '../src/lib/db'
import { sessions } from '../src/lib/session-store'
import * as checkpoint from '../src/app/api/checkpoints/analysis/route'
import * as dataset from '../src/app/api/datasets/analysis/route'
import * as similarity from '../src/app/api/datasets/analysis/similarity/route'
import * as optimize from '../src/app/api/datasets/analysis/optimize/route'
import * as validation from '../src/app/api/validation-jobs/route'
import * as validationItem from '../src/app/api/validation-jobs/[id]/route'
import * as snapshot from '../src/app/api/validation-jobs/[id]/analysis/route'
import * as reports from '../src/app/api/validation-jobs/[id]/analysis/reports/route'
import type { CheckpointTask } from '../src/lib/checkpoint-analysis-types'

async function checkLifecycle() {
  const python = process.env.CHECKPOINT_TEST_PYTHON
  if (!python) return
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'autotrain-checkpoint-'))
  const originalJob = db.trainingJob.findFirst
  const originalConfig = db.systemConfig.findFirst
  const output = path.join(root, 'weights')
  await fs.mkdir(output)
  const source = path.join(output, 'model.pt')
  await promisify(execFile)(python, ['-c',
    "import sys,torch; torch.save({'state_dict':{'backbone.conv.weight':torch.ones(2,3,3,3)},'epoch':7},sys.argv[1])", source])
  const before = await fs.readFile(source)
  Object.defineProperty(db.trainingJob, 'findFirst', { configurable: true, value: async () => ({
    id: 'fixture', name: 'fixture', status: 'completed', yamlConfig: 'metric: COCO\n',
    outputDir: output, project: { framework: 'TorchDet', user: { username: 'fixture' } },
  }) })
  Object.defineProperty(db.systemConfig, 'findFirst', { configurable: true, value: async () => ({
    userDatabasePath: root, torchPath: path.join(process.cwd(), 'torchtrain'),
    frameworkPythonMappings: JSON.stringify({ TorchDet: python }),
  }) })
  const request = (method: string, query = '', body?: unknown) =>
    new NextRequest(`http://localhost/api/checkpoints/analysis${query}`, {
      method, headers: { Cookie: 'auth-token=isolated-analysis-access-test', 'Content-Type': 'application/json' },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    })
  const wait = async (id: string) => {
    for (let attempt = 0; attempt < 200; attempt++) {
      const response = await checkpoint.GET(request('GET', `?taskId=${id}`))
      const task: CheckpointTask = (await response.json()).data
      if (task.status !== 'running') return task
      await new Promise(resolve => setTimeout(resolve, 100))
    }
    await checkpoint.DELETE(request('DELETE', `?taskId=${id}`))
    throw new Error('Worker did not finish within 20s')
  }
  try {
    const inventory = await (await checkpoint.GET(request('GET', '?jobId=fixture'))).json()
    assert.equal(inventory.data.checkpoints.length, 1)
    const input = { jobId: 'fixture', checkpoint: inventory.data.checkpoints[0].name, action: 'inspect' }
    assert.equal((await checkpoint.POST(request('POST', '', { ...input, checkpoint: '../model.pt' }))).status, 400)
    const started = await checkpoint.POST(request('POST', '', input))
    assert.equal(started.status, 202)
    const task: CheckpointTask = (await started.json()).data
    assert.equal((await checkpoint.POST(request('POST', '', input))).status, 400)
    const completed = await wait(task.id)
    assert.equal(completed.status, 'completed', completed.log)
    assert.equal(completed.report?.layers?.[0].count, 54)
    const next = await (await checkpoint.POST(request('POST', '', input))).json()
    assert.equal((await checkpoint.DELETE(request('DELETE', `?taskId=${next.data.id}`))).status, 200)
    assert.equal((await wait(next.data.id)).status, 'cancelled')
    const history = await (await checkpoint.GET(request('GET', '?jobId=fixture'))).json()
    assert.equal(history.data.history.length, 2)
    assert.deepEqual(await fs.readFile(source), before)
    console.log('Checkpoint worker: inventory confinement, spawn, concurrency, polling, persistence, cancellation and unchanged source passed.')
  } finally {
    Object.defineProperty(db.trainingJob, 'findFirst', { configurable: true, value: originalJob })
    Object.defineProperty(db.systemConfig, 'findFirst', { configurable: true, value: originalConfig })
    await fs.rm(root, { recursive: true, force: true })
  }
}

async function main() {
  const originalUser = db.user.findUnique
  const originalFirst = db.validationJob.findFirst
  const originalMany = db.validationJob.findMany
  let role = 'user'
  let jobType = 'analysis'
  let listWhere: unknown
  Object.defineProperty(db.user, 'findUnique', {
    configurable: true, value: async () => ({ id: 'analysis-access-fixture', role, status: 'active' }),
  })
  Object.defineProperty(db.validationJob, 'findFirst', {
    configurable: true, value: async () => ({ id: 'fixture', userId: 'analysis-access-fixture', type: jobType }),
  })
  Object.defineProperty(db.validationJob, 'findMany', {
    configurable: true, value: async (args: { where: unknown }) => { listWhere = args.where; return [] },
  })
  const token = 'isolated-analysis-access-test'
  const context = { params: Promise.resolve({ id: 'fixture' }) }
  const request = (method = 'GET', query = '', body?: unknown, authenticated = true) =>
    new NextRequest(`http://localhost/api/test${query}`, {
      method, headers: { ...(authenticated ? { Cookie: `auth-token=${token}` } : {}),
        'Content-Type': 'application/json' },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    })
  const routes = [
    () => checkpoint.GET(request()),
    () => checkpoint.POST(request('POST', '', {})),
    () => checkpoint.DELETE(request('DELETE')),
    () => dataset.GET(request()),
    () => similarity.GET(request()),
    () => similarity.POST(request('POST', '', {})),
    () => optimize.GET(request()),
    () => optimize.POST(request('POST', '', {})),
    () => validation.GET(request('GET', '?type=analysis')),
    () => validation.POST(request('POST', '', { type: 'analysis' })),
    () => validationItem.GET(request(), context),
    () => validationItem.PUT(request('PUT', '', {}), context),
    () => validationItem.DELETE(request('DELETE'), context),
    () => snapshot.GET(request(), context),
    () => reports.POST(request('POST', '', {}), context),
    () => reports.DELETE(request('DELETE'), context),
  ]
  try {
    for (const route of routes) assert.equal((await route()).status, 401)
    sessions.set(token, { userId: 'analysis-access-fixture', role })
    for (const route of routes) assert.equal((await route()).status, 403)
    assert.equal((await validation.GET(request())).status, 200)
    assert.deepEqual((listWhere as { type: unknown }).type, { not: 'analysis' })
    jobType = 'eval'
    assert.equal((await validationItem.PUT(request('PUT', '', { type: 'analysis' }), context)).status, 403)
    role = 'admin'
    // Session remains user: requireAdmin must use the current DB role.
    assert.equal((await checkpoint.POST(request('POST', '', {}))).status, 400)
    assert.equal((await dataset.GET(request())).status, 400)
    assert.equal((await validation.GET(request('GET', '?type=analysis'))).status, 200)
    assert.deepEqual((listWhere as { type: unknown }).type, 'analysis')
    console.log('Analysis access: 32 unauthenticated/non-admin route checks + list filtering, type escalation and admin access passed.')
    await checkLifecycle()
  } finally {
    sessions.delete(token)
    Object.defineProperty(db.user, 'findUnique', { configurable: true, value: originalUser })
    Object.defineProperty(db.validationJob, 'findFirst', { configurable: true, value: originalFirst })
    Object.defineProperty(db.validationJob, 'findMany', { configurable: true, value: originalMany })
    await db.$disconnect()
  }
}

main().catch(error => { console.error(error); process.exitCode = 1 })
