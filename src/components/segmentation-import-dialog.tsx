'use client'

import { useEffect, useRef, useState } from 'react'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { Label } from './ui/label'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription, DialogTrigger } from './ui/dialog'
import { toast } from '@/hooks/use-toast'

type ImportReport = {
  sourceRevision: string; sourceImages: number; includedImages: number; numClasses: number; classes: string[];
  excluded: { noMask: string[]; unreviewed: string[] };
  splitCounts: Record<string, number>;
  classStats: { id: number; name: string; count: number; imageCount: number }[];
  ignorePixels: number; errors: string[];
}

export function SegmentationImportDialog({ onImported }: { onImported: () => void }) {
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [projects, setProjects] = useState<{ id: string; name: string; kind?: string; images: number; imagesRoot?: string }[]>([])
  // Track the last auto-filled imagesRoot so a manual edit is not clobbered.
  const autoFilled = useRef('')
  const [form, setForm] = useState({
    annotationProjectId: '', imagesRoot: '', name: '', framework: 'PaddleSeg',
    onlyReviewed: true, splitMode: 'random', trainRatio: 0.8, seed: 0, createConfigs: 'dataset',
  })
  const [report, setReport] = useState<ImportReport | null>(null)
  const [created, setCreated] = useState<string | null>(null)
  useEffect(() => {
    if (!open) return
    fetch('/api/annotation/projects').then(async response => {
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Could not load saved annotations')
      setProjects((result.data as { id: string; name: string; kind?: string; images: number; imagesRoot?: string }[]).filter(project => project.kind === 'segmentation'))
    }).catch(error => toast({ title: 'Could not load saved annotations', description: String(error.message), variant: 'destructive' }))
  }, [open])
  const change = (value: Partial<typeof form>) => { setForm(previous => ({ ...previous, ...value })); setReport(null); setCreated(null) }
  const submit = async (preview: boolean) => {
    setBusy(true)
    try {
      const response = await fetch('/api/datasets/import-segmentation', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...form, preview, sourceRevision: report?.sourceRevision }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Import failed')
      setReport(result.data.report)
      if (!preview) {
        setCreated(result.data.project.name)
        onImported()
        toast({ title: 'Segmentation data imported', description: form.createConfigs === 'dataset'
          ? 'Project and dataset config were saved. Create the model and training configurations in Models / Training Configurations, then create and start the job in Jobs.'
          : 'Project, dataset, model and training configs were saved. Set local pre-trained weights in Models, then create and start the job in Jobs.' })
      }
    } catch (error) {
      toast({ title: preview ? 'Check failed' : 'Import failed', description: error instanceof Error ? error.message : 'Unknown error', variant: 'destructive' })
    } finally { setBusy(false) }
  }
  return <Dialog open={open} onOpenChange={value => { if (!busy) setOpen(value) }}>
    <DialogTrigger asChild><Button variant="outline">Import segmentation annotations</Button></DialogTrigger>
    <DialogContent className="sm:max-w-3xl max-h-[90vh] overflow-y-auto">
      <DialogHeader>
        <DialogTitle>Import pixel-mask segmentation data</DialogTitle>
        <DialogDescription>Generate a PaddleSeg dataset (JPEGImages + Annotations + train.txt/val.txt + class_names.txt) from a segmentation annotation set. Only images with a stored mask are imported; source images and annotations are kept.</DialogDescription>
      </DialogHeader>
      <fieldset disabled={busy || Boolean(created)} className="space-y-4">
        <div className="space-y-1"><Label htmlFor="seg-source">Active annotation set</Label>
          <select id="seg-source" className="h-10 w-full rounded border bg-background px-3" value={form.annotationProjectId} onChange={event => {
            const patch: Partial<typeof form> = { annotationProjectId: event.target.value }
            const root = projects.find(project => project.id === event.target.value)?.imagesRoot
            if (root && (!form.imagesRoot || form.imagesRoot === autoFilled.current)) {
              patch.imagesRoot = root
              autoFilled.current = root
            }
            change(patch)
          }}>
            <option value="">Select segmentation set</option>
            {projects.map(project => <option key={project.id} value={project.id}>{project.name} · {project.images} images · {project.id.slice(0, 8)}</option>)}
          </select>
          <p className="text-xs text-muted-foreground">Only active segmentation sets can be imported. Archived sets are reactivated on the Annotation page.</p>
        </div>
        <div className="space-y-1"><Label htmlFor="seg-root">Source image root on the server</Label><Input id="seg-root" value={form.imagesRoot} onChange={event => change({ imagesRoot: event.target.value })} placeholder="G:\datasets\line1\images" /></div>
        <div className="space-y-1"><Label htmlFor="seg-name">New project / dataset name</Label><Input id="seg-name" value={form.name} onChange={event => change({ name: event.target.value })} /></div>
        <div className="grid grid-cols-2 gap-4">
          <div><Label htmlFor="seg-framework">Framework</Label><select id="seg-framework" className="h-10 w-full rounded border bg-background px-3" value={form.framework} onChange={event => change({ framework: event.target.value })}><option value="PaddleSeg">PaddleSeg</option><option value="TorchSeg">TorchSeg</option></select></div>
          <div><Label htmlFor="seg-split">Data split</Label><select id="seg-split" className="h-10 w-full rounded border bg-background px-3" value={form.splitMode} onChange={event => change({ splitMode: event.target.value })}><option value="random">Random split (ratio and seed)</option><option value="existing">Use the splits saved in the annotation set</option></select></div>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div><Label htmlFor="seg-configs">Configs to create</Label>
            <select id="seg-configs" className="h-10 w-full rounded border bg-background px-3" value={form.createConfigs} onChange={event => change({ createConfigs: event.target.value })}>
              <option value="dataset">Dataset config only</option>
              <option value="all">Dataset + model + training params (three configs)</option>
            </select>
          </div>
          <div className="flex items-end gap-2 pb-1">
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={form.onlyReviewed} onChange={event => change({ onlyReviewed: event.target.checked })} />Reviewed images only</label>
          </div>
        </div>
        {form.splitMode === 'random' && <>
          <p className="text-sm text-muted-foreground">Images sharing a capture batch (group) stay in one split; ungrouped images are split independently. Train and val are never left empty while more than one group exists.</p>
          <div className="grid grid-cols-2 gap-3">
            <div><Label htmlFor="seg-ratio">Train ratio</Label><Input id="seg-ratio" type="number" step={0.05} min={0.5} max={0.95} value={form.trainRatio} onChange={event => change({ trainRatio: Number(event.target.value) })} /></div>
            <div><Label htmlFor="seg-seed">Seed</Label><Input id="seg-seed" type="number" step={1} value={form.seed} onChange={event => change({ seed: Number(event.target.value) })} /></div>
          </div>
        </>}
        <Button type="button" onClick={() => submit(true)} disabled={!form.annotationProjectId || !form.name || !form.imagesRoot}>Check samples & splits</Button>
      </fieldset>
      {report && <div className="space-y-2 rounded border p-4 text-sm">
        <p>{report.sourceImages} source images → {report.includedImages} included; {report.excluded.noMask.length} without a mask, {report.excluded.unreviewed.length} unreviewed excluded. Classes ({report.numClasses}): {report.classes.join(', ')}</p>
        {Object.entries(report.splitCounts).map(([split, count]) => <p key={split}>{split}: {count} images</p>)}
        <div><p className="font-medium">Pixel stats</p>{report.classStats.map(c => <p key={c.id}>{c.id}: {c.name} — {c.count.toLocaleString()} px in {c.imageCount} image(s)</p>)}</div>
        {report.errors.length > 0 && <div className="max-h-48 overflow-y-auto text-destructive"><p>{report.errors.length} issues to fix:</p>{report.errors.map((error, index) => <p key={index}>{error}</p>)}</div>}
        {created ? <p>Created {created}. {form.createConfigs === 'dataset' ? 'Create the model and training configurations in Models / Training Configurations, then create the job in Jobs.' : 'Continue configuring in Models, Training Configurations and Jobs.'}</p> : <Button onClick={() => submit(false)} disabled={busy || report.errors.length > 0}>{busy ? 'Importing…' : form.createConfigs === 'dataset' ? 'Import & create dataset config' : 'Import & create all three configs'}</Button>}
      </div>}
    </DialogContent>
  </Dialog>
}
