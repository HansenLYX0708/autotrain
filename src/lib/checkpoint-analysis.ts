import fs from 'fs/promises'
import path from 'path'
import { randomUUID } from 'crypto'
import { spawn, type ChildProcess } from 'child_process'
import { db } from '@/lib/db'
import { getWorkDir, resolvePythonPath } from '@/lib/frameworks'
import { isInside } from '@/lib/safe-path'
import type { CheckpointAction, CheckpointTarget, CheckpointTask } from './checkpoint-analysis-types'

const globalState = globalThis as typeof globalThis & {
  checkpointWorkers?: Map<string, { child: ChildProcess; cancel: () => Promise<void> }>
  checkpointStarting?: boolean
  checkpointStartingId?: string
}
const workers = globalState.checkpointWorkers ??= new Map()
export const supportedCheckpointFrameworks = ['PaddleDetection', 'TorchDet']

export async function analysisRoot() {
  const config = await db.systemConfig.findFirst()
  if (!config?.userDatabasePath) throw new Error('请先配置用户存储目录')
  return path.join(config.userDatabasePath, '.autotrain-checkpoint-analysis')
}

export async function checkpointContext(where: Record<string, unknown>) {
  const job = await db.trainingJob.findFirst({
    where,
    include: { project: { include: { user: { select: { username: true } } } } },
  })
  if (!job) throw new Error('训练任务不存在')
  const framework = job.project.framework
  if (!supportedCheckpointFrameworks.includes(framework)) {
    throw new Error('当前支持 PaddleDetection 和 TorchDet 检测 checkpoint')
  }
  const config = await db.systemConfig.findFirst()
  const workDir = getWorkDir(framework, config)
  if (!workDir || !path.isAbsolute(workDir)) throw new Error('请配置框架源码的绝对路径')
  const roots: string[] = []
  const cliDir = job.command?.match(/--save_dir\s+"([^"]+)"/)?.[1]
  if (cliDir) roots.push(path.resolve(workDir, cliDir))
  if (job.outputDir) roots.push(path.resolve(workDir, job.outputDir))
  if (config?.userDatabasePath && job.project.user?.username) {
    const ownerRoot = path.join(config.userDatabasePath, job.project.user.username, 'jobs')
    const candidate = path.resolve(ownerRoot, job.name)
    if (isInside(ownerRoot, candidate)) roots.push(candidate)
  }
  const checkpoints: { name: string; path: string; size: number; mtime: string }[] = []
  for (const [index, root] of [...new Set(roots)].entries()) {
    const entries = await fs.readdir(root, { withFileTypes: true }).catch(() => [])
    for (const entry of entries) {
      const name = entry.isDirectory() ? `${entry.name}/model.pt` : entry.name
      if (framework === 'PaddleDetection' ? !entry.isFile() || !name.endsWith('.pdparams')
        : !name.endsWith('.pt') || /optimizer|scaler/i.test(name)) continue
      const file = path.join(root, name)
      const real = await fs.realpath(file).catch(() => null)
      const realRoot = await fs.realpath(root).catch(() => null)
      if (!real || !realRoot || !isInside(realRoot, real)) continue
      const stat = await fs.stat(real).catch(() => null)
      if (stat?.isFile() && !checkpoints.some(item => item.path === real)) {
        checkpoints.push({ name: `${index}:${name}`, path: real, size: stat.size, mtime: stat.mtime.toISOString() })
      }
    }
  }
  checkpoints.sort((a, b) => b.mtime.localeCompare(a.mtime))
  return { job, config, framework, workDir, checkpoints }
}

async function taskDirectory(id: string) {
  if (!/^[0-9a-f-]{36}$/.test(id)) throw new Error('无效任务 ID')
  return path.join(await analysisRoot(), id)
}

async function persist(dir: string, task: CheckpointTask) {
  const temporary = path.join(dir, `task-${randomUUID()}.tmp`)
  await fs.writeFile(temporary, JSON.stringify(task), 'utf8')
  await fs.rename(temporary, path.join(dir, 'task.json'))
}

export async function readCheckpointTask(id: string, withReport = true): Promise<CheckpointTask> {
  const dir = await taskDirectory(id)
  const task: CheckpointTask = JSON.parse(await fs.readFile(path.join(dir, 'task.json'), 'utf8'))
  if (task.status === 'running' && !workers.has(id) && globalState.checkpointStartingId !== id) {
    task.status = 'failed'
    task.error = '服务已重启，分析进程状态丢失；请重新运行'
    task.finishedAt = new Date().toISOString()
    await persist(dir, task)
  }
  if (withReport && task.status === 'completed') {
    task.report = JSON.parse(await fs.readFile(path.join(dir, 'report.json'), 'utf8'))
  }
  if (withReport) {
    const handle = await fs.open(path.join(dir, 'console.log'), 'r').catch(() => null)
    if (handle) {
      try {
        const stat = await handle.stat()
        const buffer = Buffer.alloc(Math.min(stat.size, 12000))
        await handle.read(buffer, 0, buffer.length, Math.max(0, stat.size - buffer.length))
        task.log = buffer.toString('utf8')
      } finally { await handle.close() }
    }
  }
  return task
}

export async function checkpointHistory(jobId: string) {
  const root = await analysisRoot()
  const entries = await fs.readdir(root, { withFileTypes: true }).catch(() => [])
  const tasks = await Promise.all(entries.filter(entry => entry.isDirectory() && /^[0-9a-f-]{36}$/.test(entry.name))
    .map(entry => readCheckpointTask(entry.name, false).catch(() => null)))
  return tasks.filter((task): task is CheckpointTask => !!task && task.jobId === jobId)
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt)).slice(0, 50)
}

export async function cancelCheckpointTask(id: string) {
  const worker = workers.get(id)
  if (!worker) throw new Error('任务已结束或服务已重启')
  await worker.cancel()
}

export interface AnalysisInput {
  checkpoint: string
  action: CheckpointAction
  target?: CheckpointTarget
  moduleSweep?: boolean
  factors?: number[]
  device: 'cpu' | 'gpu'
  calibrationSamples?: number
}

export async function startCheckpointTask(context: Awaited<ReturnType<typeof checkpointContext>>, input: AnalysisInput) {
  if (workers.size || globalState.checkpointStarting) throw new Error('已有 checkpoint 分析运行中，请等待或取消')
  const selected = context.checkpoints.find(item => item.name === input.checkpoint)
  if (!selected) throw new Error('请选择此训练任务的有效 checkpoint')
  if (input.action === 'taylor' && context.framework !== 'TorchDet') {
    throw new Error('Taylor 梯度敏感度目前仅支持 TorchDet；PaddleDetection 请使用实测消融')
  }
  if (context.job.status === 'running') throw new Error('请等待训练停止，避免读取正在写入的 checkpoint')
  const { pythonPath } = resolvePythonPath(context.framework, 0, context.config)
  if (!pythonPath) throw new Error(`请配置 ${context.framework} 的 Python 环境`)
  globalState.checkpointStarting = true
  try {
    const id = randomUUID()
    globalState.checkpointStartingId = id
    const dir = await taskDirectory(id)
    await fs.mkdir(dir, { recursive: true })
    const configFile = path.join(dir, 'config.yml')
    let yaml = context.job.yamlConfig
    if (!yaml && context.job.configPath) {
      yaml = await fs.readFile(path.resolve(context.workDir, context.job.configPath), 'utf8')
    }
    if (!yaml) throw new Error('训练任务缺少模型 YAML')
    if (/^_BASE_\s*:/m.test(yaml)) throw new Error('分析需要展开 _BASE_ 的完整训练 YAML')
    await fs.writeFile(configFile, yaml, 'utf8')
    const spec = {
      ...input, checkpoint: selected.path, framework: context.framework,
      config: configFile, workDir: context.workDir, runDir: dir,
      ...(input.moduleSweep ? { targets: ['backbone', 'neck', 'head'].map(group => ({ group })) } : {}),
    }
    const specFile = path.join(dir, 'spec.json')
    await fs.writeFile(specFile, JSON.stringify(spec), 'utf8')
    const task: CheckpointTask = {
      id, jobId: context.job.id, checkpoint: input.checkpoint, action: input.action,
      status: 'running', createdAt: new Date().toISOString(),
    }
    await persist(dir, task)
    const log = await fs.open(path.join(dir, 'console.log'), 'a')
    let child: ChildProcess
    try {
      child = spawn(pythonPath, ['-u', path.join(process.cwd(), 'tools', 'checkpoint_analysis.py'), '--spec', specFile], {
        cwd: context.workDir, shell: false, windowsHide: true,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1',
          CUDA_VISIBLE_DEVICES: input.device === 'cpu' ? '' : '0' },
        stdio: ['ignore', log.fd, log.fd],
      })
    } finally { await log.close() }
    let finished = false
    let requestedStatus: 'failed' | 'cancelled' | undefined
    let requestedError: string | undefined
    const finish = async (status: CheckpointTask['status'], error?: string) => {
      if (finished) return
      finished = true
      clearTimeout(timer)
      task.status = requestedStatus ?? status
      task.error = requestedError ?? error
      task.finishedAt = new Date().toISOString()
      // A cancelled/failed candidate is never offered for use.
      if (task.status !== 'completed') {
        for (const name of ['source.pt', 'source.pdparams', 'candidate.pt', 'candidate.pdparams']) {
          await fs.unlink(path.join(dir, name)).catch(() => {})
        }
      }
      try { await persist(dir, task) }
      finally { workers.delete(id) }
    }
    const timer = setTimeout(() => {
      requestedStatus = 'failed'
      requestedError = '分析超过 2 小时，已终止'
      child.kill()
    }, 2 * 60 * 60 * 1000)
    workers.set(id, { child, cancel: async () => {
      requestedStatus = 'cancelled'
      requestedError = '管理员取消了任务'
      child.kill()
    } })
    child.on('error', error => { void finish('failed', error.message).catch(console.error) })
    child.on('close', code => {
      void (async () => {
        const reportExists = await fs.stat(path.join(dir, 'report.json')).catch(() => null)
        await finish(code === 0 && reportExists ? 'completed' : 'failed',
          code === 0 && reportExists ? undefined : `分析进程退出 (${code})，请查看日志`)
      })().catch(console.error)
    })
    return task
  } finally {
    globalState.checkpointStarting = false
    globalState.checkpointStartingId = undefined
  }
}
