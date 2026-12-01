import { NextRequest, NextResponse } from 'next/server'
import { z } from 'zod'
import { requireAdmin, requireOwnedScope } from '@/lib/auth'
import {
  cancelCheckpointTask, checkpointContext, checkpointHistory, readCheckpointTask, startCheckpointTask,
} from '@/lib/checkpoint-analysis'

export const runtime = 'nodejs'

const targetSchema = z.object({
  group: z.enum(['backbone', 'neck', 'head']).optional(),
  layer: z.string().min(1).max(500).optional(),
  outputChannel: z.number().int().min(0).max(100000).optional(),
  inputChannel: z.number().int().min(0).max(100000).optional(),
}).strict().refine(target => !!target.group !== !!target.layer, '请选择模块或层')
  .refine(target => target.inputChannel === undefined || target.outputChannel !== undefined, '请选择输出通道')
  .refine(target => target.outputChannel === undefined || !!target.layer, '通道必须属于指定层')
const inputSchema = z.object({
  jobId: z.string().min(1),
  checkpoint: z.string().min(1),
  action: z.enum(['inspect', 'kernel', 'taylor', 'ablate', 'optimize']),
  target: targetSchema.optional(),
  moduleSweep: z.boolean().optional(),
  factors: z.array(z.number().min(0).max(2).refine(value => value !== 1)).min(1).max(5).optional(),
  device: z.enum(['cpu', 'gpu']).default('cpu'),
  calibrationSamples: z.number().int().min(1).max(64).optional(),
}).strict().superRefine((input, ctx) => {
  if (!['inspect', 'taylor'].includes(input.action) && !input.target && !(input.action === 'ablate' && input.moduleSweep)) {
    ctx.addIssue({ code: 'custom', message: '请选择分析目标' })
  }
  if (input.moduleSweep && input.action !== 'ablate') ctx.addIssue({ code: 'custom', message: '模块对比仅支持消融' })
  if (input.action === 'optimize' && !input.factors) ctx.addIssue({ code: 'custom', message: '请提供搜索倍率' })
  if (input.action === 'kernel' && !input.target?.layer) ctx.addIssue({ code: 'custom', message: '请选择卷积层' })
})

function failure(error: unknown) {
  return NextResponse.json({ success: false, error: error instanceof Error ? error.message : 'Checkpoint 分析失败' }, { status: 400 })
}

export async function GET(request: NextRequest) {
  const admin = await requireAdmin(request)
  if (admin instanceof NextResponse) return admin
  try {
    const taskId = request.nextUrl.searchParams.get('taskId')
    if (taskId) return NextResponse.json({ success: true, data: await readCheckpointTask(taskId) })
    const jobId = request.nextUrl.searchParams.get('jobId')
    if (!jobId) throw new Error('jobId is required')
    const scope = await requireOwnedScope(request, jobId)
    if (scope instanceof NextResponse) return scope
    const context = await checkpointContext(scope.where)
    return NextResponse.json({ success: true, data: {
      checkpoints: context.checkpoints,
      history: await checkpointHistory(jobId),
    } })
  } catch (error) { return failure(error) }
}

export async function POST(request: NextRequest) {
  const admin = await requireAdmin(request)
  if (admin instanceof NextResponse) return admin
  try {
    const input = inputSchema.parse(await request.json())
    const scope = await requireOwnedScope(request, input.jobId)
    if (scope instanceof NextResponse) return scope
    const task = await startCheckpointTask(await checkpointContext(scope.where), input)
    return NextResponse.json({ success: true, data: task }, { status: 202 })
  } catch (error) { return failure(error) }
}

export async function DELETE(request: NextRequest) {
  const admin = await requireAdmin(request)
  if (admin instanceof NextResponse) return admin
  try {
    await cancelCheckpointTask(request.nextUrl.searchParams.get('taskId') || '')
    return NextResponse.json({ success: true })
  } catch (error) { return failure(error) }
}
