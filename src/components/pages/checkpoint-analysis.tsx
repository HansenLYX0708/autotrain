'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import { useAuth } from '@/contexts/auth-context'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Badge } from '@/components/ui/badge'
import { copyText } from '@/lib/browser-safe'
import type { CheckpointAction, CheckpointReport, CheckpointTarget, CheckpointTask } from '@/lib/checkpoint-analysis-types'
import { Loader2, Search, Cpu, Download } from 'lucide-react'

interface Job { id: string; name: string; status: string; project: { name: string; framework: string } }
interface Inventory { checkpoints: { name: string; path: string; size: number }[]; history: CheckpointTask[] }
const selectStyle = 'h-10 rounded-md border bg-background px-3 text-sm w-full'
const groupNames: Record<string, string> = { backbone: 'Backbone', neck: 'Neck', head: 'Head', other: '未归类' }
const actionNames: Record<string, string> = { inspect: '权重结构', kernel: '卷积核', taylor: 'Taylor 敏感度', ablate: '消融实验', optimize: '权重搜索' }
const number = (value: number | null | undefined) => value == null ? '—' : value.toLocaleString(undefined, { maximumSignificantDigits: 5 })
const points = (value: number) => `${value > 0 ? '+' : ''}${(value * 100).toFixed(3)}`
async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  const body = await response.json()
  if (!response.ok || body.success === false) throw new Error(body.error || '请求失败')
  return body.data
}

export function CheckpointAnalysisPage() {
  const { user } = useAuth()
  return user?.role === 'admin' ? <AnalysisWorkspace /> : null
}

function AnalysisWorkspace() {
  const [jobs, setJobs] = useState<Job[]>([])
  const [jobId, setJobId] = useState('')
  const [inventory, setInventory] = useState<Inventory>({ checkpoints: [], history: [] })
  const [checkpoint, setCheckpoint] = useState('')
  const [task, setTask] = useState<CheckpointTask | null>(null)
  const [inspection, setInspection] = useState<CheckpointReport | null>(null)
  const [kernel, setKernel] = useState<CheckpointReport['kernel']>()
  const [experiment, setExperiment] = useState<CheckpointReport | null>(null)
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [device, setDevice] = useState('cpu')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const [layer, setLayer] = useState('')
  const [group, setGroup] = useState<'backbone' | 'neck' | 'head'>('backbone')
  const [mode, setMode] = useState('group')
  const [outputChannel, setOutputChannel] = useState(0)
  const [inputChannel, setInputChannel] = useState(0)
  const [factors, setFactors] = useState('0.9, 0.95, 1.05, 1.1')
  const [calibrationSamples, setCalibrationSamples] = useState(16)
  const [sensitivityOrder, setSensitivityOrder] = useState('low')
  const busy = pending || task?.status === 'running'
  const supportsTaylor = jobs.find(job => job.id === jobId)?.project.framework === 'TorchDet'

  useEffect(() => {
    let active = true
    api<Job[]>('/api/training-jobs').then(data => {
      if (active) setJobs(data.filter(job => ['PaddleDetection', 'TorchDet'].includes(job.project.framework)))
    }).catch(err => { if (active) setError(String(err.message)) })
    return () => { active = false }
  }, [])

  useEffect(() => {
    let active = true
    setInventory({ checkpoints: [], history: [] })
    setCheckpoint('')
    setTask(null)
    setInspection(null)
    setKernel(undefined)
    setExperiment(null)
    setLayer('')
    setError('')
    if (jobId) {
      api<Inventory>(`/api/checkpoints/analysis?jobId=${encodeURIComponent(jobId)}`)
        .then(data => {
          if (active) {
            setInventory(data)
            setCheckpoint(data.checkpoints[0]?.name || '')
            const running = data.history.find(item => item.status === 'running')
            if (running) setTask(running)
          }
        }).catch(err => { if (active) setError(String(err.message)) })
    }
    return () => { active = false }
  }, [jobId])

  const acceptTask = useCallback((value: CheckpointTask) => {
    setTask(value)
    setInventory(previous => ({
      ...previous, history: [value, ...previous.history.filter(item => item.id !== value.id)].slice(0, 50),
    }))
    if (value.report?.layers) {
      setInspection(value.report); setPage(0); setLayer(''); setMode('group')
      setKernel(undefined); setExperiment(null)
    }
    if (value.report?.kernel) setKernel(value.report.kernel)
    if (value.report?.trials) setExperiment(value.report)
  }, [])

  useEffect(() => {
    if (task?.status !== 'running') return
    let active = true
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const value = await api<CheckpointTask>(`/api/checkpoints/analysis?taskId=${task.id}`)
        if (!active) return
        acceptTask(value)
        if (value.status === 'running') timer = setTimeout(poll, 2000)
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : '状态查询失败')
          timer = setTimeout(poll, 5000)
        }
      }
    }
    void poll()
    return () => { active = false; clearTimeout(timer) }
  }, [task?.id, task?.status, acceptTask])

  const layers = useMemo(() => (inspection?.layers || [])
    .filter(item => `${item.name} ${item.group}`.toLowerCase().includes(query.toLowerCase())), [inspection, query])
  const selectedLayer = inspection?.layers?.find(item => item.name === layer)
  const filters = useMemo(() => [...(kernel?.filters || [])].sort((a, b) => (a.rms ?? Infinity) - (b.rms ?? Infinity)), [kernel])
  const sensitivityByLayer = useMemo(() => new Map(inspection?.sensitivity?.layers.map(item => [item.name, item]) || []), [inspection])
  const rankedChannels = useMemo(() => (inspection?.sensitivity?.layers || [])
    .filter(item => item.shape.length === 4 && item.score !== null)
    .flatMap(item => item.channels.map(channel => ({ ...channel, layer: item.name, group: item.group })))
    .sort((a, b) => sensitivityOrder === 'low' ? a.score - b.score : b.score - a.score)
    .slice(0, 24), [inspection, sensitivityOrder])
  const target: CheckpointTarget = mode === 'group' ? { group } : {
    layer,
    ...(mode === 'filter' || mode === 'kernel' ? { outputChannel } : {}),
    ...(mode === 'kernel' ? { inputChannel } : {}),
  }

  const start = async (action: CheckpointAction, moduleSweep = false) => {
    setError('')
    setPending(true)
    try {
      const scales = factors.split(/[,，\s]+/).filter(Boolean).map(Number)
      if (action === 'optimize' && (!scales.length || scales.length > 5 || scales.some(value => !Number.isFinite(value) || value < 0 || value > 2 || value === 1))) {
        throw new Error('输入 1–5 个倍率，范围 0–2，不含 1；原始权重自动作为基线')
      }
      if (action === 'taylor' && (!Number.isInteger(calibrationSamples) || calibrationSamples < 1 || calibrationSamples > 64)) {
        throw new Error('Taylor 校准样本数须为 1–64 的整数')
      }
      const result = await api<CheckpointTask>('/api/checkpoints/analysis', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId, checkpoint, action, device,
          ...(!['inspect', 'taylor'].includes(action) && !moduleSweep ? {
            target: action === 'kernel' ? { layer, outputChannel, inputChannel } : target,
          } : {}),
          ...(moduleSweep ? { moduleSweep: true } : {}),
          ...(action === 'optimize' ? { factors: [...new Set(scales)] } : {}),
          ...(action === 'taylor' ? { calibrationSamples } : {}),
        }),
      })
      acceptTask(result)
    } catch (err) { setError(err instanceof Error ? err.message : '启动失败') }
    finally { setPending(false) }
  }

  const openHistory = async (id: string) => {
    setPending(true)
    setError('')
    try {
      const result = await api<CheckpointTask>(`/api/checkpoints/analysis?taskId=${id}`)
      if (result.checkpoint !== checkpoint) {
        setInspection(null); setKernel(undefined); setExperiment(null); setLayer('')
      }
      setCheckpoint(result.checkpoint)
      acceptTask(result)
    } catch (err) { setError(err instanceof Error ? err.message : '读取失败') }
    finally { setPending(false) }
  }

  const download = () => {
    if (!task?.report) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(task, null, 2)], { type: 'application/json' }))
    const anchor = document.createElement('a')
    anchor.href = url; anchor.download = `checkpoint-${task.id}.json`; anchor.click()
    URL.revokeObjectURL(url)
  }

  return <div className="p-6 space-y-6">
    <div>
      <h1 className="text-2xl font-bold flex items-center gap-2"><Cpu /> Checkpoint 分析与权重实验</h1>
      <p className="text-muted-foreground mt-2">拆解模型权重，测量指定模块、层或卷积核对检测指标的影响。当前支持 PaddleDetection / TorchDet。</p>
    </div>
    {error && <div role="alert" className="border border-destructive text-destructive rounded-lg p-3 whitespace-pre-wrap">{error}</div>}
    <Card>
      <CardHeader><CardTitle>选择模型</CardTitle><CardDescription>结构分析无需数据；消融和搜索使用训练任务 YAML 中的完整 EvalDataset。CPU 为默认设备，GPU 使用设备 0。</CardDescription></CardHeader>
      <CardContent className="space-y-4">
        <div className="grid md:grid-cols-3 gap-4">
          <div className="space-y-2"><Label htmlFor="checkpoint-job">训练任务</Label>
            <select id="checkpoint-job" className={selectStyle} value={jobId} disabled={busy} onChange={event => setJobId(event.target.value)}>
              <option value="">选择训练任务</option>
              {jobs.map(job => <option key={job.id} value={job.id}>{job.project.name} / {job.name} ({job.project.framework})</option>)}
            </select>
          </div>
          <div className="space-y-2"><Label htmlFor="checkpoint-file">Checkpoint</Label>
            <select id="checkpoint-file" className={selectStyle} value={checkpoint} disabled={busy} onChange={event => {
              setCheckpoint(event.target.value); setInspection(null); setKernel(undefined); setExperiment(null); setTask(null); setLayer('')
            }}>
              <option value="">选择权重文件</option>
              {inventory.checkpoints.map(item => <option key={item.name} value={item.name}>{item.name} · {(item.size / 1048576).toFixed(1)} MB</option>)}
            </select>
          </div>
          <div className="space-y-2"><Label htmlFor="checkpoint-device">实验设备</Label>
            <select id="checkpoint-device" className={selectStyle} value={device} disabled={busy} onChange={event => setDevice(event.target.value)}>
              <option value="cpu">CPU</option><option value="gpu">GPU 0</option>
            </select>
          </div>
        </div>
        {jobId && !inventory.checkpoints.length && <p className="text-sm text-muted-foreground">尚未找到可用权重，请确认任务已保存 checkpoint、输出目录与框架路径有效。</p>}
        <div className="flex gap-3 flex-wrap">
          <Button disabled={busy || !checkpoint} onClick={() => void start('inspect')}><Search className="mr-2 h-4 w-4" />分析权重结构</Button>
          <Button variant="outline" disabled={busy || !inspection} onClick={() => void start('ablate', true)}>对比 Backbone / Neck / Head 消融</Button>
        </div>
        <div className="flex gap-3 flex-wrap items-end">
          <div className="space-y-2"><Label htmlFor="taylor-samples">Taylor 校准样本数</Label>
            <Input id="taylor-samples" className="w-36" type="number" min={1} max={64} value={calibrationSamples}
              disabled={busy || !supportsTaylor} onChange={event => setCalibrationSamples(Number(event.target.value))} /></div>
          <Button variant="outline" disabled={busy || !checkpoint || !supportsTaylor} onClick={() => void start('taylor')}>计算梯度敏感度（TorchDet）</Button>
        </div>
        <p className="text-sm text-muted-foreground">Taylor 用固定种子抽取验证样本，计算原生检测损失梯度，固定 BN 统计且不更新权重；分数用于筛选消融候选，不等于 mAP 贡献。PaddleDetection 请使用实测消融。</p>
      </CardContent>
    </Card>
    {inspection && <>
      <div className="grid sm:grid-cols-4 gap-4">
        {inspection.groups?.map(item => <Card key={item.name}><CardHeader className="pb-2"><CardTitle className="text-base">{groupNames[item.name]}</CardTitle></CardHeader>
          <CardContent><p className="text-2xl font-semibold">{number(item.parameters)}</p><p className="text-sm text-muted-foreground">{item.tensors} 个浮点张量（包含 BN 缓冲区）</p></CardContent></Card>)}
      </div>
      <Card>
        <CardHeader><CardTitle>逐层权重</CardTitle><CardDescription>模块按名称推断；RMS 是权重均方根，不是贡献度。四维张量按常规卷积布局展示，转置卷积需按实际布局解释。</CardDescription></CardHeader>
        <CardContent className="space-y-3">
          <Input aria-label="搜索参数层" placeholder="搜索 backbone / neck / head 或参数名" value={query} onChange={event => { setQuery(event.target.value); setPage(0) }} />
          <div className="overflow-auto max-h-[440px]"><table className="w-full text-sm">
            <thead><tr className="border-b text-left"><th className="p-2">参数名</th><th>模块</th><th>形状</th><th>RMS</th>{inspection.sensitivity && <th>Taylor 敏感度</th>}<th>零值</th><th>非有限值</th><th /></tr></thead>
            <tbody>{layers.slice(page * 40, (page + 1) * 40).map(item => <tr key={item.name} className={`border-b ${layer === item.name ? 'bg-accent' : ''}`}>
              <td className="p-2 font-mono text-xs">{item.name}</td><td>{groupNames[item.group]}</td><td className="whitespace-nowrap">{item.shape.join(' × ')}</td>
              <td>{number(item.rms)}</td>{inspection.sensitivity && <td>{number(sensitivityByLayer.get(item.name)?.score)}</td>}<td>{(item.zeroFraction * 100).toFixed(1)}%</td><td className={item.nonFinite ? 'text-destructive' : ''}>{item.nonFinite}</td>
              <td><Button size="sm" variant="ghost" disabled={busy} onClick={() => {
                setLayer(item.name); setMode('layer'); setOutputChannel(0); setInputChannel(0); setKernel(undefined)
              }}>选择</Button></td>
            </tr>)}</tbody>
          </table></div>
          <div className="flex items-center gap-3"><Button variant="outline" size="sm" disabled={page === 0} onClick={() => setPage(page - 1)}>上一页</Button>
            <span className="text-sm">{page + 1} / {Math.max(1, Math.ceil(layers.length / 40))} · {layers.length} 层</span>
            <Button variant="outline" size="sm" disabled={(page + 1) * 40 >= layers.length} onClick={() => setPage(page + 1)}>下一页</Button></div>
        </CardContent>
      </Card>
      {inspection.sensitivity && <Card>
        <CardHeader><CardTitle>Taylor 梯度敏感度排序</CardTitle>
          <CardDescription>实际使用 {inspection.sensitivity.samples} 张验证图片；平均检测损失 {number(inspection.sensitivity.meanLoss)}。计算每张图 |Σ(w × ∂L/∂w)| 后取均值，分别对应模块、层和输出通道的权重缩放。</CardDescription></CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-3">{inspection.sensitivity.modules.map(item => <Badge key={item.name} variant="secondary">
            {groupNames[item.name]}：{number(item.score)}
          </Badge>)}</div>
          <div className="space-y-2"><Label htmlFor="sensitivity-order">输出通道排序（前 24 项）</Label>
            <select id="sensitivity-order" className={`${selectStyle} max-w-sm`} value={sensitivityOrder} onChange={event => setSensitivityOrder(event.target.value)}>
              <option value="low">低敏感度优先：筛选消融候选</option>
              <option value="high">高敏感度优先：定位敏感部分</option>
            </select></div>
          <div className="max-h-80 overflow-auto"><table className="w-full text-sm"><thead><tr className="text-left border-b"><th className="p-2">卷积层</th><th>输出通道</th><th>Taylor 分数</th><th /></tr></thead>
            <tbody>{rankedChannels.map(item => <tr key={`${item.layer}:${item.index}`} className="border-b">
              <td className="p-2 font-mono text-xs">{item.layer}</td><td>{item.index}</td><td>{number(item.score)}</td><td>
                <Button size="sm" variant="ghost" disabled={busy} onClick={() => {
                  setLayer(item.layer); setOutputChannel(item.index); setInputChannel(0); setMode('filter'); setKernel(undefined)
                  document.getElementById('weight-interventions')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                }}>选择并验证</Button>
              </td>
            </tr>)}</tbody></table></div>
          <p className="text-sm text-muted-foreground">分数是损失的一阶近似；零分可能由当前样本未激活该通道造成。没有梯度的层显示「—」。不要据此直接删除通道，应继续做消融和独立留出集验证。</p>
        </CardContent>
      </Card>}
      <Card id="weight-interventions">
        <CardHeader><CardTitle>卷积核与权重干预</CardTitle><CardDescription>消融把选中权重乘以 0；搜索分别尝试倍率，每次从原始 checkpoint 出发。只保留 mAP 提升的候选文件，原文件保持不变。</CardDescription></CardHeader>
        <CardContent className="space-y-4">
          <div className="grid md:grid-cols-4 gap-4">
            <div className="space-y-2"><Label htmlFor="weight-mode">干预粒度</Label>
              <select id="weight-mode" className={selectStyle} value={mode} disabled={busy} onChange={event => setMode(event.target.value)}>
                <option value="group">模块的矩阵 / 卷积权重</option><option value="layer">整层张量</option>
                <option value="filter" disabled={!selectedLayer?.convolution}>输出通道（Filter）</option>
                <option value="kernel" disabled={!selectedLayer?.convolution}>单个二维卷积核</option>
              </select>
            </div>
            {mode === 'group' ? <div className="space-y-2"><Label htmlFor="weight-group">模块</Label>
              <select id="weight-group" className={selectStyle} value={group} disabled={busy} onChange={event => setGroup(event.target.value as typeof group)}>
                <option value="backbone">Backbone</option><option value="neck">Neck</option><option value="head">Head</option>
              </select></div> : <div className="space-y-2 md:col-span-3"><Label>选中层</Label><p className="text-sm font-mono break-all py-2">{layer || '请在上方逐层表格中选择'}</p></div>}
          </div>
          {selectedLayer?.convolution && <div className="flex flex-wrap gap-4 items-end">
            <div className="space-y-2"><Label htmlFor="output-channel">输出通道（0–{selectedLayer.shape[0] - 1}）</Label>
              <Input id="output-channel" className="w-40" type="number" min={0} max={selectedLayer.shape[0] - 1} value={outputChannel} disabled={busy} onChange={event => setOutputChannel(Number(event.target.value))} /></div>
            <div className="space-y-2"><Label htmlFor="input-channel">组内输入通道（0–{selectedLayer.shape[1] - 1}）</Label>
              <Input id="input-channel" className="w-40" type="number" min={0} max={selectedLayer.shape[1] - 1} value={inputChannel} disabled={busy} onChange={event => setInputChannel(Number(event.target.value))} /></div>
            <Button variant="outline" disabled={busy} onClick={() => void start('kernel')}>查看卷积核数值</Button>
          </div>}
          <div className="flex flex-wrap gap-3 items-end">
            <Button variant="outline" disabled={busy || (mode !== 'group' && !layer)} onClick={() => void start('ablate')}>验证选中权重的消融影响</Button>
            <div className="space-y-2"><Label htmlFor="weight-factors">搜索倍率（最多 5 个）</Label><Input id="weight-factors" value={factors} disabled={busy} onChange={event => setFactors(event.target.value)} /></div>
            <Button disabled={busy || (mode !== 'group' && !layer)} onClick={() => void start('optimize')}>搜索并保存改善候选</Button>
          </div>
          <p className="text-sm text-muted-foreground">模块实验不修改 BN 缓冲区或偏置，不等于关闭模块。需要 1 次基线 + 每个候选各 1 次完整验证；候选需另用独立留出集复验。</p>
        </CardContent>
      </Card>
    </>}
    {kernel && <Card>
      <CardHeader><CardTitle>卷积核数值</CardTitle><CardDescription className="font-mono break-all">{kernel.layer} [{kernel.outputChannel}, {kernel.inputChannel}, :, :]</CardDescription></CardHeader>
      <CardContent className="space-y-3">
        <div className="overflow-auto"><table className="font-mono text-xs"><tbody>{kernel.values.map((row, y) => <tr key={y}>{row.map((value, x) =>
          <td key={x} className={`p-2 border ${value !== null && value < 0 ? 'bg-blue-500/10' : 'bg-orange-500/10'}`}>{number(value)}</td>)}</tr>)}</tbody></table></div>
        <p className="text-sm">RMS 最小的输出通道（仅为候选筛选依据，非贡献排名）：</p>
        <div className="flex flex-wrap gap-2">{filters.slice(0, 12).map(item => <Button key={item.channel} variant="outline" size="sm" disabled={busy || !inspection} onClick={() => {
          setLayer(kernel.layer); setOutputChannel(item.channel); setMode('filter')
        }}>#{item.channel} · {number(item.rms)}</Button>)}</div>
      </CardContent>
    </Card>}
    {task && <Card>
      <CardHeader><CardTitle className="flex flex-wrap items-center gap-3">
        {task.status === 'running' && <Loader2 className="animate-spin h-5 w-5" />}{actionNames[task.action]}<Badge variant="secondary">{task.status}</Badge>
        {task.status === 'running' && <Button variant="outline" size="sm" onClick={() => {
          void api('/api/checkpoints/analysis?taskId=' + task.id, { method: 'DELETE' }).catch(err => setError(err.message))
        }}>取消任务</Button>}
        {task.report && <Button variant="outline" size="sm" onClick={download}><Download className="mr-2 h-4 w-4" />下载报告</Button>}
      </CardTitle><CardDescription>{task.checkpoint} · {new Date(task.createdAt).toLocaleString()}</CardDescription></CardHeader>
      <CardContent className="space-y-3">
        {task.error && <p className="text-destructive">{task.error}</p>}
        {task.log && <details open={task.status === 'failed'}><summary className="cursor-pointer text-sm">运行日志</summary><pre className="text-xs bg-muted p-3 max-h-64 overflow-auto whitespace-pre-wrap">{task.log}</pre></details>}
        {task.report && <p className="text-xs font-mono break-all text-muted-foreground">源文件 SHA256：{task.report.sourceSha256}</p>}
      </CardContent>
    </Card>}
    {experiment && <Card>
      <CardHeader><CardTitle>检测贡献与搜索结果</CardTitle><CardDescription>{experiment.evaluation}。数值为百分点，正的 ΔmAP 表示干预后提高；消融下降量 = 基线 − 消融。</CardDescription></CardHeader>
      <CardContent className="space-y-4">
        <p>原始 mAP：{number((experiment.baseline?.[0] ?? 0) * 100)}% · AP50：{number((experiment.baseline?.[1] ?? 0) * 100)}%</p>
        <div className="overflow-auto"><table className="w-full text-sm"><thead><tr className="border-b text-left"><th className="p-2">目标</th><th>倍率</th><th>mAP</th><th>ΔmAP</th><th>消融下降量</th></tr></thead><tbody>
          {experiment.trials?.map((trial, index) => <tr key={index} className="border-b">
            <td className="p-2 font-mono text-xs">{trial.target.group || trial.target.layer}{trial.target.outputChannel !== undefined ? ` [${trial.target.outputChannel}, ${trial.target.inputChannel ?? ':'}]` : ''}</td>
            <td>{trial.factor}</td><td>{(trial.stats[0] * 100).toFixed(3)}%</td><td>{points(trial.deltaMap)}</td><td>{trial.factor === 0 ? points(-trial.deltaMap) : '—'}</td>
          </tr>)}
        </tbody></table></div>
        {experiment.candidatePath ? <div className="rounded-lg border p-3 space-y-2">
          <p>已保存改善候选，搜索集 ΔmAP {points(experiment.bestDeltaMap || 0)} 个百分点。请在 Validation 页面指定此权重路径和独立验证数据复验。</p>
          <p className="font-mono text-xs break-all">{experiment.candidatePath}</p>
          <Button variant="outline" size="sm" onClick={() => { void copyText(experiment.candidatePath!).then(ok => {
            if (!ok) setError('无法自动复制，请选中上方路径手动复制')
          }) }}>复制候选路径</Button>
        </div> : experiment.action === 'optimize' && <p>本次搜索未找到超过原始 mAP 的候选，未保存替代权重。</p>}
        <ul className="text-sm text-muted-foreground space-y-1 list-disc pl-5">{experiment.notes.map(note => <li key={note}>{note}</li>)}</ul>
      </CardContent>
    </Card>}
    <Card>
      <CardHeader><CardTitle>如何选择分析与优化方法</CardTitle><CardDescription>当前执行权重统计、TorchDet Taylor 梯度敏感度、实测消融和局部倍率搜索。Hessian / OBS、结构剪枝和恢复微调尚未接入。</CardDescription></CardHeader>
      <CardContent className="text-sm space-y-3">
        <p><strong>Taylor 敏感度（TorchDet 已接入）：</strong>结合有标注样本的损失梯度估计通道对任务损失的敏感度，适合为大量卷积核筛选消融候选。它仍是局部近似，Fisher 二阶估计尚未接入。</p>
        <p><strong>Hessian / OBS 补偿：</strong>用曲率估计删除某个权重造成的损失，并调整其他权重补偿，适合剪枝或量化；需要校准数据和额外内存，不能只按小权重直接删除。</p>
        <p><strong>依赖图剪枝 + 恢复微调：</strong>要获得实际加速，需要同步处理残差、拼接、BN 和相邻层的维度。直接把核置零不会减少计算量。追求准确率时，优先考虑针对困难样本微调或蒸馏。</p>
        <p className="flex flex-wrap gap-4">
          <a className="underline" href="https://arxiv.org/abs/1906.10771" target="_blank" rel="noreferrer">Taylor 重要性</a>
          <a className="underline" href="https://arxiv.org/abs/2208.11580" target="_blank" rel="noreferrer">Optimal Brain Compression</a>
          <a className="underline" href="https://arxiv.org/abs/2301.12900" target="_blank" rel="noreferrer">DepGraph</a>
          <a className="underline" href="https://arxiv.org/abs/2508.05521" target="_blank" rel="noreferrer">Optimal Brain Connection（2025）</a>
        </p>
      </CardContent>
    </Card>
    {!!inventory.history.length && <Card><CardHeader><CardTitle>最近分析记录</CardTitle></CardHeader><CardContent className="space-y-2">
      {inventory.history.map(item => <button key={item.id} disabled={busy} onClick={() => void openHistory(item.id)} className="flex w-full text-left justify-between border rounded-md p-3 text-sm hover:bg-accent disabled:opacity-50 gap-3">
        <span>{actionNames[item.action]} · {item.checkpoint}</span><span>{item.status} · {new Date(item.createdAt).toLocaleString()}</span>
      </button>)}
    </CardContent></Card>}
  </div>
}
