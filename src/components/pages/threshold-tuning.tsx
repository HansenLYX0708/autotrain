'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { resolvePythonPath } from '@/lib/frameworks'
import { buildAnalysisCommand } from '@/lib/job-commands'
import {
  baselineParams,
  evaluate,
  prepareClass,
  scoreFloor,
  suggestThresholds,
  sweepClass,
  type ClassParams,
  type PreparedClass,
  type TuningEval,
} from '@/lib/det-tuning'
import type { AnalysisSnapshot } from '@/lib/det-analysis'
import { useToast } from '@/hooks/use-toast'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Slider } from '@/components/ui/slider'
import { Textarea } from '@/components/ui/textarea'
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from '@/components/ui/select'
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from '@/components/ui/dialog'
import {
  Tooltip, TooltipContent, TooltipTrigger,
} from '@/components/ui/tooltip'
import {
  ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent,
} from '@/components/ui/chart'
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Legend, ReferenceLine,
} from 'recharts'
import {
  Play, Loader2, RefreshCw, AlertCircle, FileSearch, SlidersHorizontal,
  Save, Trash2, Download, FileDown, Eye, EyeOff,
} from 'lucide-react'
import { ServerPathPicker } from '@/components/server-path-picker'

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface TrainingJob {
  id: string
  name: string
  status: string
  absoluteConfigPath?: string | null
  configPath: string | null
  outputDir: string | null
  yamlConfig: string | null
  trainingParams?: string | null
  project: { id: string; name: string; framework: string }
}

interface Checkpoint {
  name: string
  path: string
  relativePath: string
  size: number
  epoch?: number
}

interface ValidationJob {
  id: string
  name: string
  type: string
  status: string
  command: string | null
  trainingJobId: string | null
  resultJson: string | null
  resultPath: string | null
  outputLog: string | null
  createdAt: string
  project: { id: string; name: string; framework: string }
}

interface AnalysisReport {
  id: string
  name: string
  notes: string | null
  createdAt: string
  matchIou: number
  drawThreshold: number
  params: Record<string, ClassParams>
  summary: unknown
}

interface AnalysisJobResult {
  taskKind?: string
  analysisPath?: string
  imageCount?: number
  okImageCount?: number
  ngImageCount?: number
  gtCount?: number
  detCount?: number
  categoryCount?: number
  coco?: Record<string, number | null> | null
  reports?: AnalysisReport[]
}

interface SystemConfig {
  paddleDetectionPath: string
  gpuPythonMappings?: string | null
  frameworkPythonMappings?: string | null
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const fmtPct = (v: number | null | undefined) => (v == null ? 'N/A' : `${(v * 100).toFixed(1)}%`)

const getStatusBadge = (status: string) => {
  const variants: Record<string, { variant: 'default' | 'secondary' | 'destructive' | 'outline'; color: string }> = {
    running: { variant: 'default', color: 'bg-emerald-500 hover:bg-emerald-600' },
    completed: { variant: 'secondary', color: '' },
    failed: { variant: 'destructive', color: '' },
    pending: { variant: 'outline', color: '' },
  }
  return variants[status] || { variant: 'outline', color: '' }
}

const getImageUrl = (p: string) => `/api/images?path=${encodeURIComponent(p)}`

const sweepConfig = {
  imgUnderkill: { label: 'Underkill imgs', color: 'var(--chart-1)' },
  imgOverkillOk: { label: 'Overkill imgs', color: 'var(--chart-2)' },
  fn: { label: 'FN', color: 'var(--chart-3)' },
  fp: { label: 'FP', color: 'var(--chart-4)' },
} satisfies ChartConfig

const histConfig = {
  tp: { label: 'TP scores', color: 'var(--chart-1)' },
  fp: { label: 'FP scores', color: 'var(--chart-2)' },
} satisfies ChartConfig

function downloadText(filename: string, text: string, mime = 'application/json') {
  const url = window.URL.createObjectURL(new Blob([text], { type: mime }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  window.URL.revokeObjectURL(url)
}

// ---------------------------------------------------------------------------
// Image annotation dialog
// ---------------------------------------------------------------------------

interface OverlayDet {
  catId: number
  name: string
  score: number
  box: [number, number, number, number]
  kept: boolean
  ignored: boolean
}

function ImageInspectDialog({
  open, onOpenChange, imageFile, w, h, gts, dets, showFiltered, onToggleFiltered,
}: {
  open: boolean
  onOpenChange: (v: boolean) => void
  imageFile: string | null
  w: number
  h: number
  gts: { catId: number; name: string; box: [number, number, number, number]; crowd: boolean }[]
  dets: OverlayDet[]
  showFiltered: boolean
  onToggleFiltered: () => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-5xl">
        <DialogHeader>
          <DialogTitle className="text-sm font-mono break-all">{imageFile ?? ''}</DialogTitle>
          <DialogDescription>
            <span className="text-emerald-600">Green = GT</span>
            {' · '}
            <span className="text-red-600">Red = kept detection</span>
            {' · '}
            <span className="text-muted-foreground">Dashed grey = filtered out</span>
          </DialogDescription>
        </DialogHeader>
        <div className="flex justify-end">
          <Button variant="outline" size="sm" onClick={onToggleFiltered}>
            {showFiltered ? <EyeOff className="w-4 h-4 mr-1" /> : <Eye className="w-4 h-4 mr-1" />}
            {showFiltered ? 'Hide filtered' : 'Show filtered'}
          </Button>
        </div>
        {imageFile && w > 0 && h > 0 && (
          <ScrollArea className="max-h-[70vh]">
            <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto border rounded">
              <image href={getImageUrl(imageFile)} x={0} y={0} width={w} height={h} />
              {gts.map((g, i) => (
                <rect
                  key={`g${i}`}
                  x={g.box[0]} y={g.box[1]} width={g.box[2]} height={g.box[3]}
                  fill="none" stroke="#16a34a" strokeWidth={Math.max(2, w / 400)}
                  strokeDasharray={g.crowd ? '6 4' : undefined}
                />
              ))}
              {dets.filter((d) => d.kept || showFiltered).map((d, i) => (
                <g key={`d${i}`}>
                  <rect
                    x={d.box[0]} y={d.box[1]} width={d.box[2]} height={d.box[3]}
                    fill="none"
                    stroke={d.kept ? '#dc2626' : '#9ca3af'}
                    strokeWidth={Math.max(2, w / 400)}
                    strokeDasharray={d.kept ? undefined : '5 4'}
                  />
                  {d.kept && (
                    <text
                      x={d.box[0]} y={Math.max(10, d.box[1] - 4)}
                      fill="#dc2626" fontSize={Math.max(12, w / 60)}
                    >{`${d.name} ${d.score.toFixed(2)}`}</text>
                  )}
                </g>
              ))}
            </svg>
          </ScrollArea>
        )}
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export function ThresholdTuningPage() {
  const { toast } = useToast()

  const [trainingJobs, setTrainingJobs] = useState<TrainingJob[]>([])
  const [analysisJobs, setAnalysisJobs] = useState<ValidationJob[]>([])
  const [selectedJobId, setSelectedJobId] = useState('')
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([])
  const [selectedCheckpoint, setSelectedCheckpoint] = useState('')
  const [saveDir, setSaveDir] = useState('')
  const [altAnnoPath, setAltAnnoPath] = useState('')
  const [altImageDir, setAltImageDir] = useState('')
  const [systemConfig, setSystemConfig] = useState<SystemConfig | null>(null)
  const [running, setRunning] = useState(false)
  const [loading, setLoading] = useState(true)

  // Loaded analysis
  const [selectedRunId, setSelectedRunId] = useState('')
  const [snapshot, setSnapshot] = useState<AnalysisSnapshot | null>(null)
  const [jobResult, setJobResult] = useState<AnalysisJobResult | null>(null)
  const [loadError, setLoadError] = useState('')

  // Tuning state
  const [paramsByCat, setParamsByCat] = useState<Record<number, ClassParams>>({})
  const [matchIou, setMatchIou] = useState(0.5)
  const [drawThreshold, setDrawThreshold] = useState(0.5)
  const [suggestBasis, setSuggestBasis] = useState<'image' | 'instance'>('image')
  const [suggestMaxUnderkill, setSuggestMaxUnderkill] = useState(0)
  const [detailCatId, setDetailCatId] = useState<number | null>(null)
  const [showFiltered, setShowFiltered] = useState(true)
  const [sampleTab, setSampleTab] = useState<'underkill' | 'overkill'>('underkill')
  const [sampleCatFilter, setSampleCatFilter] = useState<string>('all')
  const [inspectImageId, setInspectImageId] = useState<number | null>(null)

  // Reports
  const [reportName, setReportName] = useState('')
  const [reportNotes, setReportNotes] = useState('')
  const [savingReport, setSavingReport] = useState(false)

  const pdJobs = useMemo(
    () => trainingJobs.filter((j) => j.project?.framework === 'PaddleDetection'),
    [trainingJobs],
  )
  const selectedJob = useMemo(
    () => pdJobs.find((j) => j.id === selectedJobId) ?? null,
    [pdJobs, selectedJobId],
  )
  const selectedRun = useMemo(
    () => analysisJobs.find((j) => j.id === selectedRunId) ?? null,
    [analysisJobs, selectedRunId],
  )

  // ---- data fetching -------------------------------------------------------

  const fetchTrainingJobs = useCallback(async () => {
    try {
      const r = await fetch('/api/training-jobs?limit=100')
      if (r.ok) setTrainingJobs((await r.json()).data ?? [])
    } catch (e) { console.error(e) } finally { setLoading(false) }
  }, [])

  const fetchAnalysisJobs = useCallback(async () => {
    try {
      const r = await fetch('/api/validation-jobs?type=analysis')
      if (r.ok) setAnalysisJobs((await r.json()).data ?? [])
    } catch (e) { console.error(e) }
  }, [])

  const fetchSystemConfig = useCallback(async () => {
    try {
      const r = await fetch('/api/settings')
      if (r.ok) { const d = await r.json(); setSystemConfig(d.data ?? d) }
    } catch (e) { console.error(e) }
  }, [])

  useEffect(() => {
    fetchTrainingJobs()
    fetchAnalysisJobs()
    fetchSystemConfig()
  }, [fetchTrainingJobs, fetchAnalysisJobs, fetchSystemConfig])

  const fetchCheckpoints = async (jobId: string) => {
    try {
      const r = await fetch(`/api/checkpoints?jobId=${jobId}`)
      if (r.ok) {
        const d = await r.json()
        setSaveDir(d.saveDir || '')
        setCheckpoints(d.checkpoints || [])
        setSelectedCheckpoint(d.checkpoints?.[0]?.relativePath ?? '')
      }
    } catch (e) { console.error(e) }
  }

  useEffect(() => {
    setCheckpoints([])
    setSelectedCheckpoint('')
    setSaveDir('')
    if (selectedJobId) fetchCheckpoints(selectedJobId)
  }, [selectedJobId])

  // Poll while any analysis job is running
  useEffect(() => {
    const hasActive = analysisJobs.some((j) => j.status === 'running' || j.status === 'pending')
    if (!hasActive) return
    const t = setInterval(fetchAnalysisJobs, 3000)
    return () => clearInterval(t)
  }, [analysisJobs, fetchAnalysisJobs])

  const getPythonPath = (job: TrainingJob | null): string => {
    if (!job) return 'python'
    let gpuIds = '0'
    try { gpuIds = JSON.parse(job.trainingParams || '{}').gpuIds || '0' } catch { /* default */ }
    const gpu = String(gpuIds).split(',')[0].trim()
    return resolvePythonPath('PaddleDetection', gpu, systemConfig).pythonPath || 'python'
  }

  const previewCommand = () => {
    if (!selectedJob?.configPath && !selectedJob?.absoluteConfigPath) return null
    if (!selectedCheckpoint) return null
    return buildAnalysisCommand({
      framework: 'PaddleDetection',
      configPath: selectedJob.absoluteConfigPath || selectedJob.configPath || '',
      weightsPath: selectedCheckpoint,
      outputEvalDir: `${saveDir || 'output'}/analysis/<jobId>`,
      evalDatasetOverride: altAnnoPath && altImageDir
        ? {
            datasetDir: altAnnoPath.replace(/\\/g, '/').replace(/\/[^/]*$/, ''),
            annoPath: altAnnoPath.replace(/\\/g, '/').split('/').pop(),
            imageDir: altImageDir,
          }
        : undefined,
      python: getPythonPath(selectedJob),
    })
  }

  const runAnalysis = async () => {
    if (!selectedJob || !selectedCheckpoint) return
    if (Boolean(altAnnoPath) !== Boolean(altImageDir)) {
      toast({ title: 'Both alternate-dataset fields required', variant: 'destructive' })
      return
    }
    setRunning(true)
    try {
      const r = await fetch('/api/validation-jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId: selectedJob.project.id,
          trainingJobId: selectedJob.id,
          name: `Analysis: ${selectedJob.name}`,
          type: 'analysis',
          configPath: selectedJob.absoluteConfigPath || selectedJob.configPath,
          weightsPath: selectedCheckpoint,
          saveDir: saveDir || undefined,
          analysisAnnoPath: altAnnoPath || undefined,
          analysisImageDir: altImageDir || undefined,
          runImmediately: true,
        }),
      })
      const d = await r.json()
      if (r.ok) {
        toast({ title: 'Analysis started' })
        fetchAnalysisJobs()
      } else {
        toast({ title: 'Failed to start', description: d.error, variant: 'destructive' })
      }
    } catch (e) {
      console.error(e)
    } finally {
      setRunning(false)
    }
  }

  const loadRun = async (job: ValidationJob) => {
    setSelectedRunId(job.id)
    setLoadError('')
    setSnapshot(null)
    try {
      setJobResult(job.resultJson ? JSON.parse(job.resultJson) : null)
    } catch {
      setJobResult(null)
    }
    if (job.status !== 'completed') return
    try {
      const r = await fetch(`/api/validation-jobs/${job.id}/analysis`)
      if (!r.ok) {
        const d = await r.json().catch(() => ({}))
        setLoadError(d.error || `HTTP ${r.status}`)
        return
      }
      const snap = (await r.json()) as AnalysisSnapshot
      setSnapshot(snap)
      setDrawThreshold(snap.effective.drawThreshold)
      setDetailCatId(snap.categories[0]?.id ?? null)
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e))
    }
  }

  // Reset tuning state when a new snapshot loads
  useEffect(() => {
    if (!snapshot) return
    setParamsByCat(baselineParams(snapshot, snapshot.effective.drawThreshold))
    setMatchIou(0.5)
  }, [snapshot])

  // ---- tuning engine (memoised) --------------------------------------------

  const floor = snapshot ? scoreFloor(snapshot) : 0

  // prepareClass depends on area/side/NMS/matchIou only — score threshold is
  // evaluated later. Reuse previous results per class when those inputs did
  // not change.
  const preparedRef = useRef<Map<number, { sig: string; prep: PreparedClass }>>(new Map())
  const prepared = useMemo(() => {
    const out = new Map<number, PreparedClass>()
    if (!snapshot) return out
    const next = new Map<number, { sig: string; prep: PreparedClass }>()
    for (const cat of snapshot.categories) {
      const p = paramsByCat[cat.id]
      const sig = `${p?.minArea ?? 0}|${p?.minSide ?? 0}|${p?.nmsIou ?? ''}|${matchIou}`
      const cached = preparedRef.current.get(cat.id)
      if (cached && cached.sig === sig) {
        out.set(cat.id, cached.prep)
        next.set(cat.id, cached)
      } else {
        const prep = prepareClass(snapshot, cat.id, p ?? {}, matchIou)
        out.set(cat.id, prep)
        next.set(cat.id, { sig, prep })
      }
    }
    preparedRef.current = next
    return out
  }, [snapshot, paramsByCat, matchIou])

  const evalResult = useMemo<TuningEval | null>(() => {
    if (!snapshot) return null
    return evaluate(snapshot, paramsByCat, { matchIou, prepared })
  }, [snapshot, paramsByCat, matchIou, prepared])

  const baseline = useMemo(() => {
    if (!snapshot) return null
    const baseParams = baselineParams(snapshot, drawThreshold)
    const basePrepared = new Map<number, PreparedClass>()
    for (const cat of snapshot.categories) {
      basePrepared.set(cat.id, prepareClass(snapshot, cat.id, baseParams[cat.id], matchIou))
    }
    return { params: baseParams, eval: evaluate(snapshot, baseParams, { matchIou, prepared: basePrepared }) }
  }, [snapshot, drawThreshold, matchIou])

  const okImageIds = useMemo(() => {
    if (!snapshot) return new Set<number>()
    const ng = new Set(snapshot.gts.filter((g) => g[6] !== 1).map((g) => g[0]))
    return new Set(snapshot.images.map((im) => im.id).filter((id) => !ng.has(id)))
  }, [snapshot])

  const detailSweep = useMemo(() => {
    if (!snapshot || detailCatId == null) return null
    const prep = prepared.get(detailCatId)
    if (!prep) return null
    return sweepClass(snapshot, prep, okImageIds, floor)
  }, [snapshot, detailCatId, prepared, okImageIds, floor])

  const imageById = useMemo(() => {
    const m = new Map<number, { file: string; w: number; h: number }>()
    snapshot?.images.forEach((im) => m.set(im.id, { file: im.file, w: im.w, h: im.h }))
    return m
  }, [snapshot])

  const catName = useCallback(
    (id: number) => snapshot?.categories.find((c) => c.id === id)?.name ?? `class_${id}`,
    [snapshot],
  )

  // Per-image overlay data for the inspect dialog
  const inspectData = useMemo(() => {
    if (!snapshot || inspectImageId == null) return null
    const gts = snapshot.gts
      .filter((g) => g[0] === inspectImageId)
      .map((g) => ({ catId: g[1], name: catName(g[1]), box: [g[2], g[3], g[4], g[5]] as [number, number, number, number], crowd: g[6] === 1 }))
    const dets: OverlayDet[] = []
    for (const [catId, prep] of prepared) {
      const t = paramsByCat[catId]?.scoreThreshold ?? floor
      for (const d of prep.dets) {
        if (d.imageId !== inspectImageId) continue
        dets.push({
          catId,
          name: catName(catId),
          score: d.score,
          box: [d.x, d.y, d.w, d.h],
          kept: (d.status === 'tp' || d.status === 'fp') && d.score >= t,
          ignored: d.status === 'ignored',
        })
      }
    }
    return { gts, dets }
  }, [snapshot, inspectImageId, prepared, paramsByCat, floor, catName])

  const updateParam = (catId: number, patch: Partial<ClassParams>) => {
    setParamsByCat((prev) => ({ ...prev, [catId]: { ...prev[catId], ...patch } }))
  }

  const resetToBaseline = () => {
    if (baseline) setParamsByCat(baseline.params)
  }

  const applySuggestions = () => {
    if (!snapshot) return
    const suggestions = suggestThresholds(snapshot, prepared, {
      basis: suggestBasis,
      maxUnderkillRate: suggestMaxUnderkill / 100,
      floor,
    })
    setParamsByCat((prev) => {
      const next = { ...prev }
      for (const s of suggestions) {
        next[s.catId] = { ...(next[s.catId] ?? baseline?.params[s.catId] ?? { scoreThreshold: floor, minArea: 0, minSide: 0, nmsIou: null }), scoreThreshold: s.scoreThreshold }
      }
      return next
    })
    const infeasible = suggestions.filter((s) => s.infeasible)
    if (infeasible.length > 0) {
      toast({
        title: 'Underkill target unreachable',
        description: `${infeasible.map((s) => catName(s.catId)).join(', ')} exceed the target even at the score floor; kept at floor.`,
        variant: 'destructive',
      })
    } else {
      toast({ title: 'Suggestions applied' })
    }
  }

  // ---- reports --------------------------------------------------------------

  const reports = jobResult?.reports ?? []

  const saveReport = async () => {
    if (!selectedRunId || !reportName.trim()) return
    setSavingReport(true)
    try {
      const r = await fetch(`/api/validation-jobs/${selectedRunId}/analysis/reports`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: reportName.trim(),
          notes: reportNotes || undefined,
          matchIou,
          drawThreshold,
          params: paramsByCat,
          summary: evalResult ? { image: evalResult.image, instances: evalResult.instances } : null,
        }),
      })
      if (r.ok) {
        setReportName('')
        setReportNotes('')
        toast({ title: 'Report saved' })
        fetchAnalysisJobs().then(() => {
          // refresh jobResult from the updated row
          fetch(`/api/validation-jobs/${selectedRunId}`).then(async (res) => {
            if (res.ok) {
              const d = await res.json()
              try { setJobResult(JSON.parse(d.data.resultJson)) } catch { /* keep */ }
            }
          })
        })
      } else {
        const d = await r.json()
        toast({ title: 'Save failed', description: d.error, variant: 'destructive' })
      }
    } finally {
      setSavingReport(false)
    }
  }

  const deleteReport = async (reportId: string) => {
    const r = await fetch(`/api/validation-jobs/${selectedRunId}/analysis/reports?reportId=${reportId}`, { method: 'DELETE' })
    if (r.ok) {
      setJobResult((prev) => prev ? { ...prev, reports: (prev.reports ?? []).filter((x) => x.id !== reportId) } : prev)
    }
  }

  const loadReport = (rep: AnalysisReport) => {
    const next: Record<number, ClassParams> = {}
    for (const [k, v] of Object.entries(rep.params)) next[Number(k)] = v
    setParamsByCat(next)
    setMatchIou(rep.matchIou)
    setDrawThreshold(rep.drawThreshold)
    toast({ title: `Loaded report "${rep.name}"` })
  }

  const exportJson = () => {
    if (!snapshot || !evalResult) return
    downloadText(`threshold-tuning-${selectedRunId}.json`, JSON.stringify({
      job: selectedRun?.name, matchIou, drawThreshold, params: paramsByCat,
      evaluation: evalResult, effective: snapshot.effective,
    }, null, 2))
  }

  const exportCsv = () => {
    if (!snapshot || !evalResult) return
    const rows = [
      ['class', 'gt_instances', 'gt_images', 'score_threshold', 'min_area', 'min_side', 'nms_iou',
        'tp', 'fn', 'fp', 'recall', 'precision', 'img_underkill', 'img_underkill_escaped',
        'img_overkill_ok', 'img_misclass', 'underkill_rate', 'overkill_rate'].join(','),
      ...evalResult.perClass.map((c) => {
        const p = paramsByCat[c.catId]
        return [c.name, c.gtInstances, c.gtImages, p?.scoreThreshold, p?.minArea, p?.minSide, p?.nmsIou ?? '',
          c.tp, c.fn, c.fp, c.recall ?? '', c.precision ?? '', c.imgUnderkill, c.imgUnderkillEscaped,
          c.imgOverkillOk, c.imgMisclass, c.underkillRate ?? '', c.overkillRate ?? ''].join(',')
      }),
    ]
    downloadText(`threshold-tuning-${selectedRunId}.csv`, rows.join('\n'), 'text/csv')
  }

  // ---- render ---------------------------------------------------------------

  if (loading) {
    return <div className="flex items-center justify-center h-[600px]"><Loader2 className="w-8 h-8 animate-spin text-muted-foreground" /></div>
  }

  const nms = snapshot?.effective.nms

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Threshold Tuning</h1>
          <p className="text-muted-foreground">
            Per-class post-processing analysis for PaddleDetection models — trade off underkill (missed defects) vs overkill (false calls). Reports are analysis-only and never affect deployment, inference or export.
          </p>
        </div>
        <Button variant="outline" onClick={() => { fetchTrainingJobs(); fetchAnalysisJobs() }}>
          <RefreshCw className="w-4 h-4 mr-2" />Refresh
        </Button>
      </div>

      {/* Run card */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-lg">Run Analysis</CardTitle>
          <CardDescription>Evaluate a checkpoint with COCO eval and collect every detection for per-class tuning</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <Label>Training Job (PaddleDetection)</Label>
              <Select value={selectedJobId} onValueChange={setSelectedJobId}>
                <SelectTrigger className="mt-1.5"><SelectValue placeholder="Select a training job" /></SelectTrigger>
                <SelectContent>
                  {pdJobs.length === 0 ? (
                    <SelectItem value="none" disabled>No PaddleDetection jobs</SelectItem>
                  ) : pdJobs.map((j) => (
                    <SelectItem key={j.id} value={j.id}>
                      <div className="flex items-center gap-2">
                        <span>{j.name}</span>
                        <Badge variant={getStatusBadge(j.status).variant} className={getStatusBadge(j.status).color}>{j.status}</Badge>
                      </div>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div>
              <Label>Checkpoint</Label>
              <Select value={selectedCheckpoint} onValueChange={setSelectedCheckpoint} disabled={checkpoints.length === 0}>
                <SelectTrigger className="mt-1.5"><SelectValue placeholder={checkpoints.length === 0 ? 'No checkpoints' : 'Select checkpoint'} /></SelectTrigger>
                <SelectContent>
                  {checkpoints.map((cp) => (
                    <SelectItem key={cp.path} value={cp.relativePath}>
                      <div className="flex items-center gap-2">
                        <span>{cp.name}</span>
                        {cp.epoch !== undefined && <Badge variant="outline" className="text-xs">Epoch {cp.epoch}</Badge>}
                      </div>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div>
              <Label>Alternate annotation JSON (optional)</Label>
              <div className="flex gap-2 mt-1.5">
                <Input value={altAnnoPath} onChange={(e) => setAltAnnoPath(e.target.value)} placeholder="COCO json — leave empty to use the training eval set" />
                <ServerPathPicker mode="file-or-dir" value={altAnnoPath} onSelect={setAltAnnoPath} title="Select COCO annotation JSON" />
              </div>
            </div>
            <div>
              <Label>Alternate image directory (optional)</Label>
              <div className="flex gap-2 mt-1.5">
                <Input value={altImageDir} onChange={(e) => setAltImageDir(e.target.value)} placeholder="Image folder for the alternate annotations" />
                <ServerPathPicker mode="dir" value={altImageDir} onSelect={setAltImageDir} title="Select image directory" />
              </div>
            </div>
          </div>
          <div className="p-4 rounded-lg border bg-muted/50">
            <div className="text-sm font-medium mb-2">Generated Command</div>
            <code className="text-xs break-all block">{previewCommand() || 'Select a training job and checkpoint first'}</code>
          </div>
          <Button onClick={runAnalysis} disabled={!selectedJob || !selectedCheckpoint || running}>
            {running ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Play className="w-4 h-4 mr-2" />}
            Run Analysis
          </Button>
        </CardContent>
      </Card>

      {/* Runs list */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-lg flex items-center gap-2"><FileSearch className="w-5 h-5" />Analysis Runs</CardTitle>
          <CardDescription>Select a completed run to load its snapshot into the tuner</CardDescription>
        </CardHeader>
        <CardContent>
          {analysisJobs.length === 0 ? (
            <p className="text-sm text-muted-foreground">No analysis runs yet.</p>
          ) : (
            <div className="space-y-2">
              {analysisJobs.map((j) => (
                <button
                  key={j.id}
                  onClick={() => loadRun(j)}
                  className={`w-full flex items-center justify-between rounded-lg border p-3 text-left text-sm transition-colors ${selectedRunId === j.id ? 'border-primary bg-primary/5' : 'hover:bg-accent'}`}
                >
                  <div>
                    <div className="font-medium">{j.name}</div>
                    <div className="text-xs text-muted-foreground">{new Date(j.createdAt).toLocaleString()} · {j.project?.name}</div>
                  </div>
                  <div className="flex items-center gap-2">
                    {(j.status === 'running' || j.status === 'pending') && <Loader2 className="w-4 h-4 animate-spin" />}
                    <Badge variant={getStatusBadge(j.status).variant} className={getStatusBadge(j.status).color}>{j.status}</Badge>
                  </div>
                </button>
              ))}
            </div>
          )}
          {selectedRun && selectedRun.status === 'failed' && selectedRun.outputLog && (
            <ScrollArea className="mt-3 h-[160px] w-full rounded border bg-muted/30 p-2">
              <pre className="text-xs whitespace-pre-wrap font-mono">{selectedRun.outputLog}</pre>
            </ScrollArea>
          )}
          {loadError && (
            <div className="mt-3 flex items-center gap-2 text-sm text-destructive"><AlertCircle className="w-4 h-4" />{loadError}</div>
          )}
        </CardContent>
      </Card>

      {snapshot && evalResult && baseline && (
        <>
          {/* Effective params */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-lg flex items-center gap-2"><SlidersHorizontal className="w-5 h-5" />Model Effective Parameters</CardTitle>
              <CardDescription>Paddle applies these globally to all classes — there are no per-class thresholds in the model.</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                <div><span className="text-muted-foreground">Architecture:</span> <span className="font-medium">{snapshot.effective.architecture ?? 'N/A'}</span></div>
                <div><span className="text-muted-foreground">Metric:</span> <span className="font-medium">{snapshot.effective.metric ?? 'N/A'}</span></div>
                <div><span className="text-muted-foreground">Eval size:</span> <span className="font-medium">{snapshot.effective.evalSize?.join(' × ') ?? 'N/A'}</span></div>
                <div><span className="text-muted-foreground">Classes:</span> <span className="font-medium">{snapshot.categories.length}</span></div>
                <div><span className="text-muted-foreground">Images (NG/OK):</span> <span className="font-medium">{evalResult.image.ngImages} / {evalResult.image.okImages}</span></div>
                <div><span className="text-muted-foreground">GT / Dets:</span> <span className="font-medium">{snapshot.gts.length} / {snapshot.dets.length}</span></div>
                {jobResult?.coco?.mAP != null && (
                  <div><span className="text-muted-foreground">mAP@0.5:0.95:</span> <span className="font-medium">{(jobResult.coco.mAP * 100).toFixed(2)}%</span></div>
                )}
                <div>
                  <span className="text-muted-foreground">Deployment baseline (draw_threshold):</span>
                  <Input
                    type="number" min={0} max={1} step={0.01} value={drawThreshold}
                    onChange={(e) => setDrawThreshold(Number(e.target.value))}
                    className="mt-1 w-28 h-8"
                  />
                </div>
              </div>
              {nms ? (
                <div className="mt-4 rounded-lg border p-3 text-sm">
                  <span className="font-medium">NMS:</span> {nms.name} at <code>{nms.path}</code>
                  {' · '}score floor <strong>{nms.scoreThreshold ?? 'N/A'}</strong>
                  {' · '}IoU <strong>{nms.nmsThreshold ?? 'N/A'}</strong>
                  {' · '}keep_top_k <strong>{nms.keepTopK ?? 'N/A'}</strong>
                  {' · '}nms_top_k <strong>{nms.nmsTopK ?? 'N/A'}</strong>
                  {!nms.tunable && <span className="text-muted-foreground"> (not MultiClassNMS — NMS IoU tuning disabled)</span>}
                </div>
              ) : (
                <div className="mt-4 rounded-lg border border-amber-300 bg-amber-50 dark:bg-amber-950/20 p-3 text-sm text-amber-700 dark:text-amber-400">
                  No NMS block found in the merged config — NMS IoU tuning is disabled and there is no score floor.
                </div>
              )}
            </CardContent>
          </Card>

          {/* Global controls */}
          <Card>
            <CardContent className="pt-6 flex flex-wrap items-end gap-4">
              <div>
                <Label>Match IoU</Label>
                <Input type="number" min={0.05} max={1} step={0.05} value={matchIou}
                  onChange={(e) => setMatchIou(Math.min(1, Math.max(0.05, Number(e.target.value))))}
                  className="mt-1 w-24" />
              </div>
              <Button variant="outline" onClick={resetToBaseline}>Reset to baseline</Button>
              <div className="flex items-end gap-2 rounded-lg border p-3">
                <div>
                  <Label>Auto-suggest basis</Label>
                  <Select value={suggestBasis} onValueChange={(v) => setSuggestBasis(v as 'image' | 'instance')}>
                    <SelectTrigger className="mt-1 w-32"><SelectValue /></SelectTrigger>
                    <SelectContent>
                      <SelectItem value="image">Image level</SelectItem>
                      <SelectItem value="instance">Instance level</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                <div>
                  <Label>Max underkill rate %</Label>
                  <Input type="number" min={0} max={100} step={1} value={suggestMaxUnderkill}
                    onChange={(e) => setSuggestMaxUnderkill(Number(e.target.value))} className="mt-1 w-24" />
                </div>
                <Button onClick={applySuggestions}>Auto-suggest thresholds</Button>
              </div>
            </CardContent>
          </Card>

          {/* Summary cards */}
          <div className="grid gap-4 md:grid-cols-2">
            <Card>
              <CardHeader className="pb-2"><CardTitle className="text-base">Image level</CardTitle></CardHeader>
              <CardContent className="text-sm space-y-2">
                <div className="flex justify-between">
                  <span>Underkill (NG image, zero calls)</span>
                  <span className="font-medium">
                    {evalResult.image.underkill}/{evalResult.image.ngImages} ({fmtPct(evalResult.image.underkillRate)})
                    <Delta cur={evalResult.image.underkill} base={baseline.eval.image.underkill} invert />
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Overkill (OK image, ≥1 call)</span>
                  <span className="font-medium">
                    {evalResult.image.overkill}/{evalResult.image.okImages} ({fmtPct(evalResult.image.overkillRate)})
                    <Delta cur={evalResult.image.overkill} base={baseline.eval.image.overkill} invert />
                  </span>
                </div>
                <div className="text-xs text-muted-foreground">
                  Baseline (draw={drawThreshold}): underkill {baseline.eval.image.underkill} ({fmtPct(baseline.eval.image.underkillRate)}) · overkill {baseline.eval.image.overkill} ({fmtPct(baseline.eval.image.overkillRate)})
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-2"><CardTitle className="text-base">Instance level</CardTitle></CardHeader>
              <CardContent className="text-sm space-y-2">
                <div className="flex justify-between"><span>TP / FN / FP</span><span className="font-medium">{evalResult.instances.tp} / {evalResult.instances.fn} / {evalResult.instances.fp}</span></div>
                <div className="flex justify-between"><span>Recall</span><span className="font-medium">{fmtPct(evalResult.instances.recall)}<Delta cur={evalResult.instances.recall ?? 0} base={baseline.eval.instances.recall ?? 0} /></span></div>
                <div className="flex justify-between"><span>Precision</span><span className="font-medium">{fmtPct(evalResult.instances.precision)}<Delta cur={evalResult.instances.precision ?? 0} base={baseline.eval.instances.precision ?? 0} /></span></div>
                <div className="text-xs text-muted-foreground">
                  Baseline: TP/FN/FP {baseline.eval.instances.tp}/{baseline.eval.instances.fn}/{baseline.eval.instances.fp} · recall {fmtPct(baseline.eval.instances.recall)} · precision {fmtPct(baseline.eval.instances.precision)}
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Per-class table */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-lg">Per-class Parameters</CardTitle>
              <CardDescription>Score floor {floor} — values below it cannot be reached (the model emitted nothing there). Delta vs baseline: green = improved, red = worse.</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b text-left">
                      <th className="p-2">Class</th>
                      <th className="p-2">GT inst / imgs</th>
                      <th className="p-2">Score thr</th>
                      <th className="p-2">Min area px²</th>
                      <th className="p-2">Min side px</th>
                      <th className="p-2">NMS IoU</th>
                      <th className="p-2">TP/FN/FP</th>
                      <th className="p-2">Recall</th>
                      <th className="p-2">Precision</th>
                      <th className="p-2">Img underkill (esc)</th>
                      <th className="p-2">Img overkill OK</th>
                      <th className="p-2">Misclass</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalResult.perClass.map((c) => {
                      const p = paramsByCat[c.catId] ?? { scoreThreshold: floor, minArea: 0, minSide: 0, nmsIou: null }
                      const base = baseline.eval.perClass.find((b) => b.catId === c.catId)
                      return (
                        <tr key={c.catId} className={`border-b hover:bg-accent/50 cursor-pointer ${detailCatId === c.catId ? 'bg-primary/5' : ''}`} onClick={() => setDetailCatId(c.catId)}>
                          <td className="p-2 font-medium">{c.name}</td>
                          <td className="p-2">{c.gtInstances} / {c.gtImages}</td>
                          <td className="p-2" onClick={(e) => e.stopPropagation()}>
                            <div className="flex items-center gap-2 w-48">
                              <Input type="number" min={floor} max={1} step={0.01} value={p.scoreThreshold}
                                onChange={(e) => updateParam(c.catId, { scoreThreshold: Math.max(floor, Math.min(1, Number(e.target.value))) })}
                                className="w-20 h-7" />
                              <Slider min={floor} max={1} step={0.01} value={[p.scoreThreshold]}
                                onValueChange={([v]) => updateParam(c.catId, { scoreThreshold: v })} className="flex-1" />
                            </div>
                          </td>
                          <td className="p-2" onClick={(e) => e.stopPropagation()}>
                            <Input type="number" min={0} step={1} value={p.minArea}
                              onChange={(e) => updateParam(c.catId, { minArea: Math.max(0, Number(e.target.value)) })} className="w-20 h-7" />
                          </td>
                          <td className="p-2" onClick={(e) => e.stopPropagation()}>
                            <Input type="number" min={0} step={1} value={p.minSide}
                              onChange={(e) => updateParam(c.catId, { minSide: Math.max(0, Number(e.target.value)) })} className="w-20 h-7" />
                          </td>
                          <td className="p-2" onClick={(e) => e.stopPropagation()}>
                            {nms?.tunable ? (
                              <Input type="number" min={0.01} max={nms.nmsThreshold ?? 1} step={0.01} value={p.nmsIou ?? nms.nmsThreshold ?? ''}
                                onChange={(e) => updateParam(c.catId, { nmsIou: Math.min(nms.nmsThreshold ?? 1, Number(e.target.value)) })} className="w-20 h-7" />
                            ) : (
                              <Tooltip>
                                <TooltipTrigger asChild>
                                  <Input disabled value={p.nmsIou ?? nms?.nmsThreshold ?? '—'} className="w-20 h-7" />
                                </TooltipTrigger>
                                <TooltipContent>Only MultiClassNMS can be tuned per class</TooltipContent>
                              </Tooltip>
                            )}
                          </td>
                          <td className="p-2">{c.tp}/{c.fn}/{c.fp}</td>
                          <td className="p-2">{fmtPct(c.recall)}<Delta cur={c.recall ?? 0} base={base?.recall ?? 0} /></td>
                          <td className="p-2">{fmtPct(c.precision)}<Delta cur={c.precision ?? 0} base={base?.precision ?? 0} /></td>
                          <td className="p-2">{c.imgUnderkill} ({c.imgUnderkillEscaped})<Delta cur={c.imgUnderkill} base={base?.imgUnderkill ?? 0} invert /></td>
                          <td className="p-2">{c.imgOverkillOk}<Delta cur={c.imgOverkillOk} base={base?.imgOverkillOk ?? 0} invert /></td>
                          <td className="p-2">{c.imgMisclass}<Delta cur={c.imgMisclass} base={base?.imgMisclass ?? 0} invert /></td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          {/* Class detail */}
          {detailCatId != null && detailSweep && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-lg">Class detail — {catName(detailCatId)}</CardTitle>
                <CardDescription>Underkill/overkill and FN/FP vs score threshold; vertical line = current threshold</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-6 lg:grid-cols-2">
                <div>
                  <ChartContainer config={sweepConfig} className="h-[280px] w-full">
                    <LineChart data={detailSweep.points}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="t" className="text-xs" tickFormatter={(v) => v.toFixed(2)} />
                      <YAxis className="text-xs" allowDecimals={false} />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      <Legend />
                      <Line type="stepAfter" dataKey="imgUnderkill" stroke="var(--chart-1)" dot={false} name="Underkill imgs" />
                      <Line type="stepAfter" dataKey="imgOverkillOk" stroke="var(--chart-2)" dot={false} name="Overkill imgs" />
                      <Line type="stepAfter" dataKey="fn" stroke="var(--chart-3)" dot={false} name="FN" />
                      <Line type="stepAfter" dataKey="fp" stroke="var(--chart-4)" dot={false} name="FP" />
                      <ReferenceLine x={paramsByCat[detailCatId]?.scoreThreshold ?? floor} stroke="hsl(var(--foreground))" strokeDasharray="4 4" />
                    </LineChart>
                  </ChartContainer>
                </div>
                <div>
                  <ChartContainer config={histConfig} className="h-[280px] w-full">
                    <BarChart data={detailSweep.tpHist.map((v, i) => ({
                      bin: (detailSweep.histFloor + (i * (1 - detailSweep.histFloor)) / 20).toFixed(2),
                      tp: v, fp: detailSweep.fpHist[i],
                    }))}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="bin" className="text-xs" />
                      <YAxis className="text-xs" allowDecimals={false} />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      <Legend />
                      <Bar dataKey="tp" fill="var(--chart-1)" name="TP scores" />
                      <Bar dataKey="fp" fill="var(--chart-2)" name="FP scores" />
                    </BarChart>
                  </ChartContainer>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Samples */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-lg">Samples</CardTitle>
              <CardDescription>Images that are underkill / overkill at the current per-class thresholds</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex items-center gap-3 mb-3">
                <Tabs value={sampleTab} onValueChange={(v) => setSampleTab(v as 'underkill' | 'overkill')}>
                  <TabsList>
                    <TabsTrigger value="underkill">Underkill ({evalResult.underkillImages.length})</TabsTrigger>
                    <TabsTrigger value="overkill">Overkill ({evalResult.overkillImages.length})</TabsTrigger>
                  </TabsList>
                </Tabs>
                <Select value={sampleCatFilter} onValueChange={setSampleCatFilter}>
                  <SelectTrigger className="w-40"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All classes</SelectItem>
                    {snapshot.categories.map((c) => <SelectItem key={c.id} value={String(c.id)}>{c.name}</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>
              <ScrollArea className="h-[300px]">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                  {(sampleTab === 'underkill'
                    ? evalResult.underkillImages.filter((u) => sampleCatFilter === 'all' || u.missedCatIds.includes(Number(sampleCatFilter)))
                    : evalResult.overkillImages.filter((o) => sampleCatFilter === 'all' || o.catIds.includes(Number(sampleCatFilter)))
                  ).map((item) => {
                    const im = imageById.get(item.imageId)
                    const catIds = 'missedCatIds' in item ? item.missedCatIds : item.catIds
                    return (
                      <button key={item.imageId} onClick={() => setInspectImageId(item.imageId)} className="border rounded-lg overflow-hidden text-left hover:border-primary">
                        {im && <img src={getImageUrl(im.file)} alt="" className="w-full h-28 object-cover" loading="lazy" />}
                        <div className="p-1.5 text-xs">
                          <div className="truncate">{im?.file.split(/[\\/]/).pop()}</div>
                          <div className="text-muted-foreground truncate">
                            {catIds.map(catName).join(', ')}
                            {'escaped' in item && item.escaped && <Badge variant="destructive" className="ml-1 text-[10px]">escaped</Badge>}
                            {'maxScore' in item && <span> · max {item.maxScore.toFixed(2)}</span>}
                          </div>
                        </div>
                      </button>
                    )
                  })}
                </div>
              </ScrollArea>
            </CardContent>
          </Card>

          {/* Reports */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-lg flex items-center gap-2"><Save className="w-5 h-5" />Reports</CardTitle>
              <CardDescription>Saved parameter sets — analysis-only, nothing here affects deployment, inference or export.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-end gap-3">
                <div><Label>Name</Label><Input value={reportName} onChange={(e) => setReportName(e.target.value)} className="mt-1 w-56" placeholder="e.g. Gen3 production tradeoff" /></div>
                <div className="flex-1 min-w-48"><Label>Notes</Label><Textarea value={reportNotes} onChange={(e) => setReportNotes(e.target.value)} className="mt-1 h-9" /></div>
                <Button onClick={saveReport} disabled={!reportName.trim() || savingReport}>
                  {savingReport ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Save className="w-4 h-4 mr-2" />}Save report
                </Button>
                <Button variant="outline" onClick={exportJson}><FileDown className="w-4 h-4 mr-2" />Export JSON</Button>
                <Button variant="outline" onClick={exportCsv}><Download className="w-4 h-4 mr-2" />Export CSV</Button>
              </div>
              {reports.length > 0 && (
                <div className="space-y-2">
                  {reports.map((rep) => (
                    <div key={rep.id} className="flex items-center justify-between rounded-lg border p-3 text-sm">
                      <div>
                        <div className="font-medium">{rep.name}</div>
                        <div className="text-xs text-muted-foreground">
                          {new Date(rep.createdAt).toLocaleString()} · IoU {rep.matchIou} · draw {rep.drawThreshold}
                          {rep.notes && ` · ${rep.notes}`}
                        </div>
                      </div>
                      <div className="flex gap-2">
                        <Button variant="outline" size="sm" onClick={() => loadReport(rep)}>Load</Button>
                        <Button variant="outline" size="sm" onClick={() => deleteReport(rep.id)}><Trash2 className="w-4 h-4" /></Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}

      <ImageInspectDialog
        open={inspectImageId != null}
        onOpenChange={(v) => { if (!v) setInspectImageId(null) }}
        imageFile={inspectImageId != null ? imageById.get(inspectImageId)?.file ?? null : null}
        w={inspectImageId != null ? imageById.get(inspectImageId)?.w ?? 0 : 0}
        h={inspectImageId != null ? imageById.get(inspectImageId)?.h ?? 0 : 0}
        gts={inspectData?.gts ?? []}
        dets={inspectData?.dets ?? []}
        showFiltered={showFiltered}
        onToggleFiltered={() => setShowFiltered(!showFiltered)}
      />
    </div>
  )
}

/** Coloured inline delta vs baseline. `invert` = lower is better. */
function Delta({ cur, base, invert = false }: { cur: number; base: number; invert?: boolean }) {
  const diff = cur - base
  if (Math.abs(diff) < 1e-9) return null
  const better = invert ? diff < 0 : diff > 0
  const text = invert ? `${diff > 0 ? '+' : ''}${Math.round(diff)}` : `${diff > 0 ? '+' : ''}${(diff * 100).toFixed(1)}pt`
  return (
    <span className={`ml-1 text-[10px] ${better ? 'text-emerald-600' : 'text-red-600'}`}>
      ({text})
    </span>
  )
}
