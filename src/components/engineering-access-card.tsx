'use client'

import { useEffect, useState } from 'react'
import { ShieldCheck } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Switch } from '@/components/ui/switch'
import type { EngineeringAccess } from '@/lib/engineering-access'

type Project = { id: string; name: string }
const controls = [
  ['inventory', '环境上报', 'AutoTrain 版本、GPU 状态、Python 和框架目录'],
  ['catalog', '目录共享', '分享账号可见的项目、数据集、模型、作业和评测摘要'],
  ['review', '标注协作', '导入待标注样本、核对复核进度与数据集划分'],
  ['training', '训练与评测', '需要目录共享。允许已确认的多轮计划创建训练和评测任务'],
] as const

export function EngineeringAccessCard() {
  const [saved, setSaved] = useState<EngineeringAccess>()
  const [draft, setDraft] = useState<EngineeringAccess>()
  const [projects, setProjects] = useState<Project[]>([])
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/engineering-access', { cache: 'no-store', signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw Error()
        const { data } = await response.json()
        setProjects(data.projects)
        setSaved(data.policy)
        setDraft(data.policy)
      }).catch(() => {
        if (!controller.signal.aborted) setMessage('无法读取授权，请检查管理员登录和授权文件后刷新。')
      })
    return () => controller.abort()
  }, [])

  async function apply(policy: EngineeringAccess) {
    setBusy(true)
    setMessage('')
    try {
      const response = await fetch('/api/engineering-access', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(policy),
      })
      if (!response.ok) throw Error()
      const { data } = await response.json()
      setSaved(data)
      setDraft(data)
      setMessage('授权已更新，下次请求生效。')
    } catch {
      setMessage('授权保存失败，请刷新核对。')
    } finally {
      setBusy(false)
    }
  }

  const selected = draft?.datasetProjects
  const changed = JSON.stringify(saved) !== JSON.stringify(draft)
  return (
    <Card id="engineering-access">
      <CardHeader>
        <CardTitle className="flex flex-wrap items-center gap-2">
          <ShieldCheck className="size-5" />工程中心授权
          {saved && <Badge variant={saved.enabled ? 'default' : 'secondary'}>{saved.enabled ? '已启用' : '已撤销'}</Badge>}
        </CardTitle>
        <CardDescription>对连接本机的所有工程中心生效。仍需原有账号权限和节点许可，不会自动开启派单。</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {draft && saved && <>
          <label className="flex items-center justify-between gap-4 font-medium">
            允许工程中心访问
            <Switch checked={draft.enabled} disabled={busy} onCheckedChange={enabled => setDraft({ ...draft, enabled })} />
          </label>
          <div className="divide-y rounded-lg border px-4">
            {controls.map(([key, title, hint]) => (
              <div key={key} className="space-y-3 py-3">
                <label className="flex items-center justify-between gap-4 text-sm">
                  <span><strong>{title}</strong><span className="block text-muted-foreground">{hint}</span></span>
                  <Switch aria-label={title} disabled={busy || !draft.enabled || (key === 'training' && !draft.catalog)}
                    checked={draft.enabled && draft[key] && (key !== 'training' || draft.catalog)}
                    onCheckedChange={value => setDraft({ ...draft, [key]: value,
                      ...(key === 'catalog' && !value ? { training: false } : {}) })} />
                </label>
                {key === 'inventory' && draft.enabled && draft.inventory && (
                  <fieldset disabled={busy} className="space-y-2 rounded-md bg-muted/50 p-3 text-sm">
                    <legend className="font-medium">数据集路径 · 仅限制环境上报</legend>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={selected === null}
                        onChange={e => setDraft({ ...draft, datasetProjects: e.target.checked ? null : [] })} />
                      跟随节点的项目范围（含后续新增授权）
                    </label>
                    {selected && <>
                      <p className="text-muted-foreground">仅共享下列勾选且节点允许的项目。不选则隐藏全部数据集路径和存储根目录。</p>
                      <div className="grid max-h-48 gap-2 overflow-auto sm:grid-cols-2">
                        {projects.map(p => <label key={p.id} className="flex min-w-0 items-center gap-2">
                          <input type="checkbox" checked={selected.includes(p.id)}
                            onChange={e => setDraft({ ...draft, datasetProjects: e.target.checked
                              ? [...selected, p.id] : selected.filter(id => id !== p.id) })} />
                          <span className="truncate" title={p.id}>{p.name}</span>
                        </label>)}
                      </div>
                    </>}
                  </fieldset>
                )}
              </div>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button disabled={busy || !changed} onClick={() => apply(draft)}>保存授权</Button>
            {saved.enabled && <Button variant="destructive" disabled={busy} onClick={() => {
              if (window.confirm('立即撤销全部工程中心访问？已运行的任务不会停止，已分享的信息不会被收回。')) {
                void apply({ ...saved, enabled: false })
              }
            }}>立即撤销全部</Button>}
            {changed && <Button variant="ghost" disabled={busy} onClick={() => setDraft(saved)}>放弃修改</Button>}
          </div>
          <p className="text-xs text-muted-foreground">授权独立保存。撤销不终止运行中的作业，也不删除已分享的快照。</p>
        </>}
        <p role="status" className="text-sm">{message || (!draft ? '正在读取授权…' : '')}</p>
      </CardContent>
    </Card>
  )
}
