'use client'

import { useState, useEffect, useMemo, useCallback, useRef } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Checkbox } from '@/components/ui/checkbox'
import { Progress } from '@/components/ui/progress'
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { Input } from '@/components/ui/input'
import { ChartConfig, ChartContainer } from '@/components/ui/chart'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ScatterChart, Scatter, Cell,
} from 'recharts'
import {
  BarChart3, RefreshCw, AlertTriangle, Info, Images, Play, Loader2,
} from 'lucide-react'
import { frameworkMeta, isDetection } from '@/lib/frameworks'
import { getSegColorMap, rgbToCss } from '@/lib/seg-colors'
import type {
  SplitAnalysis, SplitComparison, Recommendation, Histogram, ClassStat, ClassDetail, IssueKind,
} from '@/lib/dataset-analysis'
import type { GroupedResult, SimilarityGroup, SimilarityMember } from '@/lib/dataset-similarity'
import type { OptimizeOptions, OptimizePlan } from '@/lib/dataset-optimize'

/* ------------------------------ types ------------------------------ */

interface DatasetRow {
  id: string; name: string; format: string
  project?: { framework: string } | null
}
interface AnalysisData {
  dataset: { id: string; name: string; framework: string; format: string; numClasses: number }
  train: SplitAnalysis
  val: SplitAnalysis | null
  comparison: SplitComparison
  recommendations: Recommendation[]
}
interface SimilarityStatus {
  status: 'idle' | 'running' | 'done' | 'error'
  processed: number; total: number; error?: string; cached?: boolean
  result?: GroupedResult
}

function supportedDataset(d: DatasetRow): boolean {
  const format = d.format || frameworkMeta(d.project?.framework).datasetFormat
  return format === 'COCO' && isDetection(d.project?.framework)
}

const chartConfig = { value: { label: 'Count' } } satisfies ChartConfig
const fmtPct = (v: number) => `${(v * 100).toFixed(1)}%`
const fmtNum = (v: number, d = 1) => Number.isFinite(v) ? v.toFixed(d) : '—'

function classColors(count: number): string[] {
  return getSegColorMap(Math.max(count, 1)).map(rgbToCss)
}

/* ------------------------------ page ------------------------------ */

export function DatasetAnalysisPage() {
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [datasetId, setDatasetId] = useState('')
  const [data, setData] = useState<AnalysisData | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [split, setSplit] = useState<'train' | 'val'>('train')
  const [tab, setTab] = useState('overview')
  const [focusClassId, setFocusClassId] = useState<number | null>(null)
  // Phase B will consume this selection to write an optimised dataset.
  const [removeKeys, setRemoveKeys] = useState<Set<string>>(new Set())

  useEffect(() => {
    fetch('/api/datasets')
      .then(r => r.json())
      .then(j => {
        const rows: DatasetRow[] = j.data ?? j
        setDatasets(rows)
        const pre = sessionStorage.getItem('autotrain:analysisDatasetId')
        if (pre && rows.some(d => d.id === pre)) setDatasetId(pre)
      })
      .catch(() => setDatasets([]))
  }, [])

  const load = useCallback(async (id: string) => {
    if (!id) { setData(null); return }
    setLoading(true); setError(null)
    try {
      const res = await fetch(`/api/datasets/analysis?datasetId=${encodeURIComponent(id)}`)
      const json = await res.json()
      if (!json.success) throw new Error(json.error || 'Analysis failed')
      setData(json.data)
      if (!json.data.val) setSplit('train')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Analysis failed')
      setData(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { setRemoveKeys(new Set()); load(datasetId) }, [datasetId, load])

  const splitData: SplitAnalysis | null = data ? (split === 'val' && data.val ? data.val : data.train) : null

  // Default the focused class to the one with the most instances whenever the
  // current selection is not a class of the displayed split.
  useEffect(() => {
    if (!splitData) return
    if (focusClassId == null || !splitData.classes.some(c => c.id === focusClassId)) {
      const top = [...splitData.classes].sort((a, b) => b.instances - a.instances)[0]
      setFocusClassId(top?.id ?? null)
    }
  }, [splitData, focusClassId])

  return (
    <div className="p-6 space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-2xl font-bold flex items-center gap-2">
            <BarChart3 className="w-6 h-6" /> Dataset Analysis
          </h1>
          <p className="text-sm text-muted-foreground">
            Distribution, per-class, defect location, size and similarity statistics for COCO detection datasets.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Select value={datasetId} onValueChange={setDatasetId}>
            <SelectTrigger className="w-[320px]">
              <SelectValue placeholder="Select a dataset" />
            </SelectTrigger>
            <SelectContent>
              {datasets.map(d => (
                <SelectItem key={d.id} value={d.id} disabled={!supportedDataset(d)}>
                  {d.name}{!supportedDataset(d) ? ' (unsupported)' : ''}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button variant="outline" size="icon" onClick={() => load(datasetId)} disabled={loading || !datasetId} title="Reload">
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </Button>
          {data?.val && (
            <div className="flex rounded-md border overflow-hidden">
              {(['train', 'val'] as const).map(s => (
                <button
                  key={s}
                  onClick={() => setSplit(s)}
                  className={`px-3 py-1.5 text-sm ${split === s ? 'bg-primary text-primary-foreground' : 'bg-muted/50'}`}
                >
                  {s === 'train' ? 'Train' : 'Val'}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {error && (
        <Card><CardContent className="pt-6 text-sm text-destructive">{error}</CardContent></Card>
      )}
      {loading && (
        <Card><CardContent className="pt-6 flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="w-4 h-4 animate-spin" /> Analysing dataset…
        </CardContent></Card>
      )}
      {!loading && !data && !error && (
        <Card><CardContent className="pt-6 text-sm text-muted-foreground">
          Select a COCO detection dataset to analyse.
        </CardContent></Card>
      )}

      {data && splitData && (
        <>
          <div className="text-sm text-muted-foreground">
            {removeKeys.size > 0
              ? <span className="font-medium text-amber-600">{removeKeys.size} images marked for removal</span>
              : 'No images marked for removal'}
            {' — pick them in the Similarity tab.'}
          </div>
          <Tabs value={tab} onValueChange={setTab}>
            <TabsList>
              <TabsTrigger value="overview">Overview</TabsTrigger>
              <TabsTrigger value="classes">Classes</TabsTrigger>
              <TabsTrigger value="class">Class Detail</TabsTrigger>
              <TabsTrigger value="location">Location</TabsTrigger>
              <TabsTrigger value="size">Size</TabsTrigger>
              <TabsTrigger value="similarity">Similarity</TabsTrigger>
              <TabsTrigger value="optimize">Optimize</TabsTrigger>
            </TabsList>
            <TabsContent value="overview"><OverviewTab data={data} split={splitData} /></TabsContent>
            <TabsContent value="classes">
              <ClassesTab data={data} split={splitData} onInspect={id => { setFocusClassId(id); setTab('class') }} />
            </TabsContent>
            <TabsContent value="class">
              <ClassDetailTab data={data} split={splitData} splitName={split} classId={focusClassId} onClassChange={setFocusClassId} />
            </TabsContent>
            <TabsContent value="location"><LocationTab split={splitData} /></TabsContent>
            <TabsContent value="size"><SizeTab split={splitData} /></TabsContent>
            <TabsContent value="similarity">
              <SimilarityTab datasetId={data.dataset.id} removeKeys={removeKeys} setRemoveKeys={setRemoveKeys} />
            </TabsContent>
            <TabsContent value="optimize">
              <OptimizeTab data={data} removeKeys={removeKeys} />
            </TabsContent>
          </Tabs>
        </>
      )}
    </div>
  )
}

/* --------------------------- overview tab --------------------------- */

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="p-3 rounded-lg bg-muted/50">
      <div className="text-2xl font-bold">{value}</div>
      <div className="text-xs text-muted-foreground">{label}{sub ? ` — ${sub}` : ''}</div>
    </div>
  )
}

function OverviewTab({ data, split }: { data: AnalysisData; split: SplitAnalysis }) {
  return (
    <div className="space-y-6 mt-4">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <Kpi label="Images" value={String(split.numImages)} />
        <Kpi label="Instances" value={String(split.numAnnotations)} />
        <Kpi label="Classes" value={String(split.classes.length)} />
        <Kpi label="Background images" value={String(split.numBackgroundImages)} sub={fmtPct(split.numImages ? split.numBackgroundImages / split.numImages : 0)} />
        <Kpi label="Avg instances / image" value={fmtNum(split.annotationsPerImage.mean)} sub={`max ${split.annotationsPerImage.max}`} />
        <Kpi label="Imbalance ratio" value={split.balance.imbalanceRatio != null ? fmtNum(split.balance.imbalanceRatio) : '∞'} sub="max / min class" />
        <Kpi label="Balance (entropy)" value={fmtNum(split.balance.normalizedEntropy, 2)} sub="1.0 = perfectly balanced" />
        <Kpi label="Gini coefficient" value={fmtNum(split.balance.giniCoefficient, 2)} sub="0 = equal shares" />
      </div>

      {data.recommendations.length > 0 && (
        <Card>
          <CardHeader><CardTitle className="text-base">Recommendations</CardTitle></CardHeader>
          <CardContent className="space-y-2">
            {data.recommendations.map((r, i) => (
              <div key={i} className={`flex items-start gap-2 text-sm rounded-md p-2 ${r.level === 'warning' ? 'bg-amber-500/10 text-amber-700 dark:text-amber-400' : 'bg-muted/50 text-muted-foreground'}`}>
                {r.level === 'warning' ? <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" /> : <Info className="w-4 h-4 mt-0.5 shrink-0" />}
                <span>{r.message}</span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      <div className="grid md:grid-cols-2 gap-6">
        <Card>
          <CardHeader><CardTitle className="text-base">Annotations per image</CardTitle></CardHeader>
          <CardContent>
            <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
              <BarChart data={split.annotationsPerImage.labels.map((l, i) => ({ bin: l, count: split.annotationsPerImage.counts[i] }))}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis dataKey="bin" className="text-xs" />
                <YAxis className="text-xs" allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="count" fill="#2196f3" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ChartContainer>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Image resolutions</CardTitle>
            <CardDescription>Top {Math.min(split.imageSizes.length, 20)} by image count</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="rounded-md border max-h-[220px] overflow-auto">
              <table className="w-full text-xs">
                <thead className="bg-muted/50 sticky top-0">
                  <tr><th className="text-left font-medium p-2">Resolution</th><th className="text-right font-medium p-2">Images</th><th className="text-right font-medium p-2">Share</th></tr>
                </thead>
                <tbody>
                  {split.imageSizes.map(s => (
                    <tr key={`${s.width}x${s.height}`} className="border-t">
                      <td className="p-2 tabular-nums">{s.width} × {s.height}</td>
                      <td className="p-2 text-right tabular-nums">{s.count}</td>
                      <td className="p-2 text-right tabular-nums">{fmtPct(split.numImages ? s.count / split.numImages : 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      </div>

      {split.issues.length > 0 && (
        <Card>
          <CardHeader><CardTitle className="text-base">Data issues</CardTitle></CardHeader>
          <CardContent>
            <div className="rounded-md border overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-muted/50">
                  <tr><th className="text-left font-medium p-2">Kind</th><th className="text-right font-medium p-2">Count</th><th className="text-left font-medium p-2">Examples</th></tr>
                </thead>
                <tbody>
                  {split.issues.map(i => (
                    <tr key={i.kind} className="border-t">
                      <td className="p-2 font-mono">{i.kind}</td>
                      <td className="p-2 text-right tabular-nums">{i.count}</td>
                      <td className="p-2 text-muted-foreground truncate max-w-[400px]">{i.examples.join(', ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

/* --------------------------- classes tab --------------------------- */

function ClassesTab({ data, split, onInspect }: { data: AnalysisData; split: SplitAnalysis; onInspect?: (classId: number) => void }) {
  const maxCooc = useMemo(() => Math.max(1, ...split.cooccurrence.matrix.flat()), [split])
  const nameOf = useMemo(() => new Map(split.classes.map(c => [c.id, c.name])), [split])
  const shareData = useMemo(() => data.comparison.classes.map(c => ({
    name: c.name, train: +(c.trainShare * 100).toFixed(2), val: +(c.valShare * 100).toFixed(2),
  })), [data])
  return (
    <div className="space-y-6 mt-4">
      <Card>
        <CardHeader><CardTitle className="text-base">Instances & images per class</CardTitle></CardHeader>
        <CardContent>
          <ChartContainer config={chartConfig} className="h-[260px] w-full aspect-auto">
            <BarChart data={split.classes} margin={{ bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
              <XAxis dataKey="name" className="text-xs" interval={0} angle={-35} textAnchor="end" height={60} />
              <YAxis className="text-xs" allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="instances" name="Instances" fill="#e07b39" radius={[4, 4, 0, 0]} />
              <Bar dataKey="images" name="Images" fill="#4caf50" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ChartContainer>
        </CardContent>
      </Card>

      {data.val && (
        <Card>
          <CardHeader><CardTitle className="text-base">Train vs val share (%)</CardTitle></CardHeader>
          <CardContent>
            <ChartContainer config={chartConfig} className="h-[260px] w-full aspect-auto">
              <BarChart data={shareData} margin={{ bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis dataKey="name" className="text-xs" interval={0} angle={-35} textAnchor="end" height={60} />
                <YAxis className="text-xs" />
                <Tooltip />
                <Bar dataKey="train" name="Train %" fill="#2196f3" radius={[4, 4, 0, 0]} />
                <Bar dataKey="val" name="Val %" fill="#9c27b0" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ChartContainer>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader><CardTitle className="text-base">Per-class statistics</CardTitle></CardHeader>
        <CardContent>
          <div className="rounded-md border overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-muted/50">
                <tr>
                  <th className="text-left font-medium p-2">Class</th>
                  <th className="text-right font-medium p-2">Inst.</th>
                  <th className="text-right font-medium p-2">Img.</th>
                  <th className="text-right font-medium p-2">Share</th>
                  <th className="text-right font-medium p-2">Side p10/med/p90</th>
                  <th className="text-right font-medium p-2">Rel. side med.</th>
                  <th className="text-right font-medium p-2">S / M / L</th>
                  <th className="text-right font-medium p-2">Edge %</th>
                </tr>
              </thead>
              <tbody>
                {split.classes.map(c => (
                  <tr key={c.id} className="border-t">
                    <td className="p-2 font-medium">
                      {onInspect ? (
                        <button
                          className="text-primary hover:underline underline-offset-2"
                          title={`Inspect ${c.name}`}
                          onClick={() => onInspect(c.id)}
                        >{c.name}</button>
                      ) : c.name}
                    </td>
                    <td className="p-2 text-right tabular-nums">{c.instances}</td>
                    <td className="p-2 text-right tabular-nums">{c.images}</td>
                    <td className="p-2 text-right tabular-nums">{fmtPct(c.share)}</td>
                    <td className="p-2 text-right tabular-nums">{fmtNum(c.side.p10, 0)} / {fmtNum(c.side.median, 0)} / {fmtNum(c.side.p90, 0)}</td>
                    <td className="p-2 text-right tabular-nums">{fmtPct(c.relSideMedian)}</td>
                    <td className="p-2 text-right tabular-nums">{c.sizeBuckets.small} / {c.sizeBuckets.medium} / {c.sizeBuckets.large}</td>
                    <td className="p-2 text-right tabular-nums">{fmtPct(c.edgeTouchRate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Class co-occurrence</CardTitle>
          <CardDescription>Number of images containing both classes (diagonal = image count)</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="text-xs border-collapse">
              <thead>
                <tr>
                  <th className="p-1" />
                  {split.cooccurrence.classIds.map(id => (
                    <th key={id} className="p-1 font-medium text-muted-foreground max-w-[80px] truncate" title={nameOf.get(id)}>{nameOf.get(id)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {split.cooccurrence.classIds.map((rowId, r) => (
                  <tr key={rowId}>
                    <td className="p-1 font-medium text-muted-foreground max-w-[120px] truncate" title={nameOf.get(rowId)}>{nameOf.get(rowId)}</td>
                    {split.cooccurrence.classIds.map((colId, c) => {
                      const v = split.cooccurrence.matrix[r][c]
                      const alpha = v / maxCooc
                      return (
                        <td
                          key={colId}
                          title={`${nameOf.get(rowId)} ∩ ${nameOf.get(colId)}: ${v}`}
                          className="p-1 text-center tabular-nums min-w-[44px] border"
                          style={{ backgroundColor: `rgba(33, 150, 243, ${0.08 + 0.6 * alpha})` }}
                        >
                          {v}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

/* -------------------------- class detail tab -------------------------- */

const CLASS_ISSUE_LABELS: Record<string, string> = {
  missing_file: 'image files containing this class are missing on disk',
  invalid_bbox: 'annotations have an invalid bounding box',
  out_of_bounds: 'bounding boxes extend beyond the image bounds',
  tiny_box: 'bounding boxes are smaller than 4px on one side',
  duplicate_box: 'near-duplicate annotations (IoU > 0.95, same image)',
  missing_image_size: 'image entries lack width/height',
}

function CompareHistCard({ title, description, labels, series }: {
  title: string; description: string; labels: string[]
  series: { name: string; counts: number[]; fill: string }[]
}) {
  const rows = labels.map((bin, i) => {
    const row: Record<string, string | number> = { bin }
    series.forEach((s, j) => { row[`s${j}`] = +(s.counts[i] ?? 0).toFixed(2) })
    return row
  })
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
          <BarChart data={rows}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
            <XAxis dataKey="bin" className="text-xs" />
            <YAxis className="text-xs" unit="%" />
            <Tooltip />
            {series.map((s, j) => (
              <Bar key={s.name} dataKey={`s${j}`} name={s.name} fill={s.fill} radius={[4, 4, 0, 0]} />
            ))}
          </BarChart>
        </ChartContainer>
        <div className="flex flex-wrap gap-3 mt-2">
          {series.map(s => (
            <span key={s.name} className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <span className="w-2.5 h-2.5 rounded-sm inline-block" style={{ backgroundColor: s.fill }} />{s.name}
            </span>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}

function ClassDetailTab({ data, split, splitName, classId, onClassChange }: {
  data: AnalysisData; split: SplitAnalysis; splitName: 'train' | 'val'
  classId: number | null; onClassChange: (id: number) => void
}) {
  const colors = useMemo(() => classColors(split.classes.length), [split.classes.length])
  const colorOf = useMemo(() => new Map(split.classes.map((c, i) => [c.id, colors[i]])), [split, colors])
  const nameOf = useMemo(() => new Map(split.classes.map(c => [c.id, c.name])), [split])

  const cls = split.classes.find(c => c.id === classId) ?? null
  const detail: ClassDetail | undefined = classId != null ? split.classDetails[classId] : undefined
  const otherSplit = splitName === 'train' ? data.val : data.train
  const otherName = splitName === 'train' ? 'val' : 'train'
  const comp = data.comparison.classes.find(c => c.id === classId)

  const norm = useCallback((counts: number[] | undefined, labels: string[]) => {
    const arr = counts ?? labels.map(() => 0)
    const total = arr.reduce((a, b) => a + b, 0)
    return arr.map(v => (total > 0 ? (v / total) * 100 : 0))
  }, [])

  if (split.classes.length === 0) {
    return <div className="mt-4 text-sm text-muted-foreground">This dataset declares no classes.</div>
  }

  const classColor = cls ? colorOf.get(cls.id) ?? '#2196f3' : '#2196f3'

  const hints: Recommendation[] = []
  if (cls && detail) {
    if (cls.instances === 0) {
      hints.push({ level: 'warning', message: `Class "${cls.name}" has no instances in the ${splitName} split.` })
    } else if (cls.instances < 50) {
      hints.push({ level: 'warning', message: `Only ${cls.instances} instances of "${cls.name}" — likely too rare to learn.` })
    }
    if (data.val && comp) {
      if (comp.valInstances === 0) {
        hints.push({ level: 'warning', message: `"${cls.name}" has zero val instances — its validation mAP is meaningless.` })
      } else if (comp.trainInstances >= 20 && comp.valInstances >= 20 && comp.trainShare > 0 &&
        (comp.valShare > 2 * comp.trainShare || comp.trainShare > 2 * comp.valShare)) {
        hints.push({ level: 'warning', message: `"${cls.name}" differs between train and val by more than 2× (train ${fmtPct(comp.trainShare)} / val ${fmtPct(comp.valShare)}).` })
      }
    }
    const smallShare = cls.instances > 0 ? cls.sizeBuckets.small / cls.instances : 0
    if (smallShare > 0.4) {
      hints.push({ level: 'warning', message: `${(smallShare * 100).toFixed(0)}% of "${cls.name}" instances are small objects (<32px side).` })
    }
    if (cls.edgeTouchRate > 0.3) {
      hints.push({ level: 'warning', message: `${fmtPct(cls.edgeTouchRate)} of "${cls.name}" boxes touch the image border — many clipped boxes.` })
    }
    for (const [kind, count] of Object.entries(detail.issues)) {
      if (count) hints.push({ level: 'warning', message: `Data issue: ${count}× ${CLASS_ISSUE_LABELS[kind] ?? kind}.` })
    }
  }

  const histSeries = (hist: Histogram) => {
    const out = [
      { name: `This class (${splitName})`, counts: norm(classId != null ? hist.byClass[classId] : undefined, hist.labels), fill: '#2196f3' },
      { name: `All classes (${splitName})`, counts: norm(hist.all, hist.labels), fill: '#9e9e9e' },
    ]
    if (otherSplit) {
      const match = hist === split.sideHistogram ? otherSplit.sideHistogram
        : hist === split.relativeSideHistogram ? otherSplit.relativeSideHistogram
        : otherSplit.aspectHistogram
      out.push({ name: `This class (${otherName})`, counts: norm(classId != null ? match.byClass[classId] : undefined, hist.labels), fill: '#9c27b0' })
    }
    return out
  }

  const heatValues = (classId != null ? split.heatmap.byClass[classId] : undefined) ?? new Array(split.heatmap.grid * split.heatmap.grid).fill(0)
  const grid = split.heatmap.grid
  const heatTotal = Math.max(1, heatValues.reduce((a, b) => a + b, 0))
  const xMarg = new Array(grid).fill(0)
  const yMarg = new Array(grid).fill(0)
  heatValues.forEach((v, i) => { xMarg[i % grid] += v; yMarg[Math.floor(i / grid)] += v })

  const coocRows = (() => {
    if (classId == null || !cls) return []
    const idx = split.cooccurrence.classIds.indexOf(classId)
    if (idx < 0) return []
    return split.cooccurrence.classIds
      .map((id, c) => ({ id, count: split.cooccurrence.matrix[idx][c] }))
      .filter(r => r.id !== classId && r.count > 0)
      .sort((a, b) => b.count - a.count)
  })()

  const otherScatter = split.scatter.filter(p => p.c !== classId)
  const sampleGroups: { kind: 'smallest' | 'largest' | 'sample'; title: string }[] = [
    { kind: 'smallest', title: 'Smallest instances' },
    { kind: 'largest', title: 'Largest instances' },
    { kind: 'sample', title: 'Random samples' },
  ]

  return (
    <div className="space-y-6 mt-4">
      <div className="flex items-center gap-3 flex-wrap">
        <span className="text-sm text-muted-foreground">Class</span>
        {cls ? (
          <Select value={String(classId)} onValueChange={v => onClassChange(Number(v))}>
            <SelectTrigger className="w-[220px]"><SelectValue /></SelectTrigger>
            <SelectContent>
              {split.classes.map(c => <SelectItem key={c.id} value={String(c.id)}>{c.name}</SelectItem>)}
            </SelectContent>
          </Select>
        ) : (
          <span className="text-sm text-muted-foreground">—</span>
        )}
        {cls && (
          <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: classColor }} />
            {splitName} split
          </span>
        )}
      </div>

      {!cls || !detail ? (
        <Card><CardContent className="pt-6 text-sm text-muted-foreground">Select a class to inspect.</CardContent></Card>
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Kpi label="Instances" value={String(cls.instances)}
              sub={`#${[...split.classes].sort((a, b) => b.instances - a.instances).findIndex(c => c.id === cls.id) + 1} of ${split.classes.length}`} />
            <Kpi label="Images" value={String(cls.images)} sub={`${fmtPct(split.numImages ? cls.images / split.numImages : 0)} coverage`} />
            <Kpi label="Share" value={fmtPct(cls.share)} sub="of all instances" />
            <Kpi label="Inst. / image" value={fmtNum(detail.perImageMean)} sub={`max ${detail.perImageMax}`} />
            <Kpi label="Solo images" value={String(detail.soloImages)} sub={`${fmtPct(cls.images ? detail.soloImages / cls.images : 0)} of class images`} />
            <Kpi label="Median side" value={`${fmtNum(cls.side.median, 0)} px`} sub={`p10–p90 ${fmtNum(cls.side.p10, 0)}–${fmtNum(cls.side.p90, 0)}`} />
            <Kpi label="Rel. side median" value={fmtPct(cls.relSideMedian)} sub="√(box/image area)" />
            <Kpi label="Aspect median" value={fmtNum(cls.aspectMedian, 2)} sub="w / h" />
            <Kpi label="Edge-touch" value={fmtPct(cls.edgeTouchRate)} sub="boxes at image border" />
            <Kpi label="S / M / L" value={`${cls.sizeBuckets.small} / ${cls.sizeBuckets.medium} / ${cls.sizeBuckets.large}`} sub="COCO size buckets" />
            {data.val && comp && (
              <Kpi label="Train / Val instances" value={`${comp.trainInstances} / ${comp.valInstances}`}
                sub={`train ${fmtPct(comp.trainShare)} / val ${fmtPct(comp.valShare)} share`} />
            )}
          </div>

          {hints.length > 0 && (
            <Card>
              <CardHeader><CardTitle className="text-base">Hints for "{cls.name}"</CardTitle></CardHeader>
              <CardContent className="space-y-2">
                {hints.map((r, i) => (
                  <div key={i} className={`flex items-start gap-2 text-sm rounded-md p-2 ${r.level === 'warning' ? 'bg-amber-500/10 text-amber-700 dark:text-amber-400' : 'bg-muted/50 text-muted-foreground'}`}>
                    {r.level === 'warning' ? <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" /> : <Info className="w-4 h-4 mt-0.5 shrink-0" />}
                    <span>{r.message}</span>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}

          <div className="grid lg:grid-cols-3 gap-6">
            <CompareHistCard title="Object side" description="% of instances — √(w·h) in px" labels={split.sideHistogram.labels} series={histSeries(split.sideHistogram)} />
            <CompareHistCard title="Relative side" description="% of instances — √(box/image area)" labels={split.relativeSideHistogram.labels} series={histSeries(split.relativeSideHistogram)} />
            <CompareHistCard title="Aspect ratio" description="% of instances — w / h" labels={split.aspectHistogram.labels} series={histSeries(split.aspectHistogram)} />
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            <Card>
              <CardHeader><CardTitle className="text-base">Instances per image</CardTitle>
                <CardDescription>Images containing "{cls.name}" by number of its boxes</CardDescription></CardHeader>
              <CardContent>
                <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
                  <BarChart data={split.annotationsPerImage.labels.slice(1).map((l, i) => ({ bin: l, count: detail.perImageHistogram[i + 1] ?? 0 }))}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                    <XAxis dataKey="bin" className="text-xs" />
                    <YAxis className="text-xs" allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="count" fill={classColor} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ChartContainer>
              </CardContent>
            </Card>
            <Card>
              <CardHeader><CardTitle className="text-base">Size buckets</CardTitle>
                <CardDescription>This class vs all classes (% of instances)</CardDescription></CardHeader>
              <CardContent>
                <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
                  <BarChart data={(['small', 'medium', 'large'] as const).map(b => ({
                    bucket: b,
                    cls: cls.instances > 0 ? +(cls.sizeBuckets[b] / cls.instances * 100).toFixed(2) : 0,
                    all: split.numAnnotations > 0
                      ? +(split.classes.reduce((a, c) => a + c.sizeBuckets[b], 0) / split.numAnnotations * 100).toFixed(2)
                      : 0,
                  }))}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                    <XAxis dataKey="bucket" className="text-xs" />
                    <YAxis className="text-xs" unit="%" />
                    <Tooltip />
                    <Bar dataKey="cls" name="This class" fill={classColor} radius={[4, 4, 0, 0]} />
                    <Bar dataKey="all" name="All classes" fill="#9e9e9e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ChartContainer>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">Location</CardTitle>
              <CardDescription>Bounding-box centres of "{cls.name}" over a {grid}×{grid} grid, with X/Y marginals (% of boxes)</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-6 items-start">
                <Heatmap values={heatValues} grid={grid} />
                <div className="flex-1 min-w-[260px] space-y-4">
                  <ChartContainer config={chartConfig} className="h-[140px] w-full aspect-auto">
                    <BarChart data={xMarg.map((v, i) => ({ x: String(i), pct: +(v / heatTotal * 100).toFixed(2) }))}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="x" className="text-xs" />
                      <YAxis className="text-xs" unit="%" />
                      <Tooltip />
                      <Bar dataKey="pct" name="X %" fill={classColor} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ChartContainer>
                  <ChartContainer config={chartConfig} className="h-[140px] w-full aspect-auto">
                    <BarChart data={yMarg.map((v, i) => ({ y: String(i), pct: +(v / heatTotal * 100).toFixed(2) }))}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="y" className="text-xs" />
                      <YAxis className="text-xs" unit="%" />
                      <Tooltip />
                      <Bar dataKey="pct" name="Y %" fill={classColor} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ChartContainer>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader><CardTitle className="text-base">Box width × height</CardTitle>
              <CardDescription>"{cls.name}" boxes (colour) over all other classes (grey, log axes)</CardDescription></CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={320}>
                <ScatterChart margin={{ bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                  <XAxis dataKey="w" type="number" scale="log" domain={['auto', 'auto']} name="width" className="text-xs" label={{ value: 'width px', position: 'insideBottomRight', offset: -4 }} allowDataOverflow />
                  <YAxis dataKey="h" type="number" scale="log" domain={['auto', 'auto']} name="height" className="text-xs" allowDataOverflow />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} formatter={(v: number, name: string) => [fmtNum(v, 0), name]} />
                  <Scatter data={otherScatter} fill="#9e9e9e" fillOpacity={0.15} isAnimationActive={false} />
                  <Scatter data={detail.scatter} fill={classColor} fillOpacity={0.7} isAnimationActive={false} />
                </ScatterChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <div className="grid md:grid-cols-2 gap-6">
            <Card>
              <CardHeader><CardTitle className="text-base">Co-occurring classes</CardTitle>
                <CardDescription>Images containing "{cls.name}" that also contain each class</CardDescription></CardHeader>
              <CardContent>
                <div className="rounded-md border overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead className="bg-muted/50">
                      <tr><th className="text-left font-medium p-2">Class</th><th className="text-right font-medium p-2">Images together</th><th className="text-right font-medium p-2">% of class images</th></tr>
                    </thead>
                    <tbody>
                      {coocRows.length === 0 && (
                        <tr><td colSpan={3} className="p-2 text-muted-foreground">No co-occurring classes.</td></tr>
                      )}
                      {coocRows.map(r => (
                        <tr key={r.id} className="border-t">
                          <td className="p-2 font-medium">{nameOf.get(r.id) ?? r.id}</td>
                          <td className="p-2 text-right tabular-nums">{r.count}</td>
                          <td className="p-2 text-right tabular-nums">{fmtPct(cls.images ? r.count / cls.images : 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="text-xs text-muted-foreground mt-2">
                  {detail.soloImages} images contain only "{cls.name}" ({fmtPct(cls.images ? detail.soloImages / cls.images : 0)} of its images).
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardHeader><CardTitle className="text-base">Image resolutions</CardTitle>
                <CardDescription>Resolutions of images containing "{cls.name}"</CardDescription></CardHeader>
              <CardContent>
                <div className="rounded-md border max-h-[260px] overflow-auto">
                  <table className="w-full text-xs">
                    <thead className="bg-muted/50 sticky top-0">
                      <tr><th className="text-left font-medium p-2">Resolution</th><th className="text-right font-medium p-2">Images</th><th className="text-right font-medium p-2">Share</th></tr>
                    </thead>
                    <tbody>
                      {detail.imageSizes.length === 0 && (
                        <tr><td colSpan={3} className="p-2 text-muted-foreground">No image size information.</td></tr>
                      )}
                      {detail.imageSizes.map(s => (
                        <tr key={`${s.width}x${s.height}`} className="border-t">
                          <td className="p-2 tabular-nums">{s.width} × {s.height}</td>
                          <td className="p-2 text-right tabular-nums">{s.count}</td>
                          <td className="p-2 text-right tabular-nums">{fmtPct(cls.images ? s.count / cls.images : 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          </div>

          {detail.samples.length > 0 && (
            <Card>
              <CardHeader><CardTitle className="text-base">Sample images</CardTitle>
                <CardDescription>"{cls.name}" boxes in colour, other classes dashed grey — click a tile for the full image</CardDescription></CardHeader>
              <CardContent className="space-y-4">
                {sampleGroups.map(g => {
                  const items = detail.samples.filter(s => s.kind === g.kind)
                  if (items.length === 0) return null
                  return (
                    <div key={g.kind}>
                      <div className="text-xs font-medium text-muted-foreground mb-2">{g.title}</div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        {items.map((s, i) => (
                          <a key={i} href={`/api/datasets/image?path=${encodeURIComponent(s.path)}`} target="_blank" rel="noreferrer"
                            className="border rounded-md overflow-hidden block hover:ring-2 hover:ring-primary/50">
                            <div className="relative bg-muted" style={{ aspectRatio: s.width > 0 && s.height > 0 ? `${s.width}/${s.height}` : '1/1' }}>
                              {/* thumbnails via the local image API */}
                              <img src={`/api/datasets/image?path=${encodeURIComponent(s.path)}&thumb=256`} alt={s.fileName} loading="lazy" className="w-full h-full object-contain" />
                              {s.width > 0 && s.height > 0 && (
                                <svg viewBox={`0 0 ${s.width} ${s.height}`} className="absolute inset-0 w-full h-full" preserveAspectRatio="xMidYMid meet">
                                  {s.otherBoxes.map((b, j) => (
                                    <rect key={`o${j}`} x={b[0]} y={b[1]} width={b[2]} height={b[3]}
                                      fill="none" stroke="#9e9e9e" strokeWidth={1.5} strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
                                  ))}
                                  {s.boxes.map((b, j) => (
                                    <rect key={`b${j}`} x={b[0]} y={b[1]} width={b[2]} height={b[3]}
                                      fill="none" stroke={classColor} strokeWidth={2} vectorEffect="non-scaling-stroke" />
                                  ))}
                                </svg>
                              )}
                            </div>
                            <div className="p-1.5 text-[10px] truncate" title={s.fileName}>
                              {s.fileName} · {s.boxes.length} box{s.boxes.length === 1 ? '' : 'es'}
                            </div>
                          </a>
                        ))}
                      </div>
                    </div>
                  )
                })}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  )
}

/* --------------------------- location tab --------------------------- */

function LocationTab({ split }: { split: SplitAnalysis }) {
  const [cls, setCls] = useState<string>('all')
  const grid = split.heatmap.grid
  const values = cls === 'all' ? split.heatmap.all : split.heatmap.byClass[Number(cls)] ?? new Array(grid * grid).fill(0)
  return (
    <div className="space-y-6 mt-4">
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <CardTitle className="text-base">Defect location heatmap</CardTitle>
              <CardDescription>Normalised bounding-box centres over a {grid}×{grid} grid</CardDescription>
            </div>
            <ClassPicker classes={split.classes} value={cls} onChange={setCls} />
          </div>
        </CardHeader>
        <CardContent>
          <Heatmap values={values} grid={grid} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle className="text-base">Edge-touch rate per class</CardTitle>
          <CardDescription>Boxes touching the image border (clipped defects are harder to learn)</CardDescription></CardHeader>
        <CardContent>
          <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
            <BarChart data={split.classes.map(c => ({ name: c.name, rate: +(c.edgeTouchRate * 100).toFixed(1) }))} margin={{ bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
              <XAxis dataKey="name" className="text-xs" interval={0} angle={-35} textAnchor="end" height={60} />
              <YAxis className="text-xs" unit="%" />
              <Tooltip />
              <Bar dataKey="rate" name="Edge %" fill="#f44336" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ChartContainer>
        </CardContent>
      </Card>
    </div>
  )
}

function Heatmap({ values, grid }: { values: number[]; grid: number }) {
  const max = Math.max(1, ...values)
  return (
    <div
      className="grid w-full max-w-[560px] aspect-square border"
      style={{ gridTemplateColumns: `repeat(${grid}, 1fr)` }}
    >
      {values.map((v, i) => (
        <div
          key={i}
          title={`cell (${i % grid}, ${Math.floor(i / grid)}): ${v} boxes`}
          style={{ backgroundColor: `rgba(224, 123, 57, ${v === 0 ? 0.02 : 0.06 + 0.85 * (v / max)})` }}
        />
      ))}
    </div>
  )
}

function ClassPicker({ classes, value, onChange, allowAll = true }: { classes: ClassStat[]; value: string; onChange: (v: string) => void; allowAll?: boolean }) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger className="w-[200px]"><SelectValue /></SelectTrigger>
      <SelectContent>
        {allowAll && <SelectItem value="all">All classes</SelectItem>}
        {classes.map(c => <SelectItem key={c.id} value={String(c.id)}>{c.name}</SelectItem>)}
      </SelectContent>
    </Select>
  )
}

/* ----------------------------- size tab ----------------------------- */

function HistogramCard({ title, description, hist, classes }: { title: string; description: string; hist: Histogram; classes: ClassStat[] }) {
  const [cls, setCls] = useState('all')
  const counts = cls === 'all' ? hist.all : hist.byClass[Number(cls)] ?? hist.labels.map(() => 0)
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div><CardTitle className="text-base">{title}</CardTitle><CardDescription>{description}</CardDescription></div>
          <ClassPicker classes={classes} value={cls} onChange={setCls} />
        </div>
      </CardHeader>
      <CardContent>
        <ChartContainer config={chartConfig} className="h-[220px] w-full aspect-auto">
          <BarChart data={hist.labels.map((l, i) => ({ bin: l, count: counts[i] }))}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
            <XAxis dataKey="bin" className="text-xs" />
            <YAxis className="text-xs" allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" fill="#2196f3" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ChartContainer>
      </CardContent>
    </Card>
  )
}

function SizeTab({ split }: { split: SplitAnalysis }) {
  const colors = useMemo(() => classColors(split.classes.length), [split.classes.length])
  const colorOf = useMemo(() => new Map(split.classes.map((c, i) => [c.id, colors[i]])), [split, colors])
  const bucketData = useMemo(() => split.classes.map(c => ({
    name: c.name, small: c.sizeBuckets.small, medium: c.sizeBuckets.medium, large: c.sizeBuckets.large,
  })), [split])
  return (
    <div className="space-y-6 mt-4">
      <div className="grid lg:grid-cols-3 gap-6">
        <HistogramCard title="Object side" description="√(w·h) in px" hist={split.sideHistogram} classes={split.classes} />
        <HistogramCard title="Relative side" description="√(box/image area)" hist={split.relativeSideHistogram} classes={split.classes} />
        <HistogramCard title="Aspect ratio" description="w / h" hist={split.aspectHistogram} classes={split.classes} />
      </div>

      <Card>
        <CardHeader><CardTitle className="text-base">Size buckets per class</CardTitle>
          <CardDescription>COCO buckets: small &lt;32² px, medium &lt;96² px</CardDescription></CardHeader>
        <CardContent>
          <ChartContainer config={chartConfig} className="h-[260px] w-full aspect-auto">
            <BarChart data={bucketData} margin={{ bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
              <XAxis dataKey="name" className="text-xs" interval={0} angle={-35} textAnchor="end" height={60} />
              <YAxis className="text-xs" allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="small" stackId="a" fill="#f44336" />
              <Bar dataKey="medium" stackId="a" fill="#ff9800" />
              <Bar dataKey="large" stackId="a" fill="#4caf50" />
            </BarChart>
          </ChartContainer>
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle className="text-base">Box width × height</CardTitle>
          <CardDescription>≤{split.scatter.length} sampled boxes, coloured by class (log axes)</CardDescription></CardHeader>
        <CardContent>
          <ResponsiveContainer width="100%" height={360}>
            <ScatterChart margin={{ bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
              <XAxis dataKey="w" type="number" scale="log" domain={['auto', 'auto']} name="width" className="text-xs" label={{ value: 'width px', position: 'insideBottomRight', offset: -4 }} allowDataOverflow />
              <YAxis dataKey="h" type="number" scale="log" domain={['auto', 'auto']} name="height" className="text-xs" allowDataOverflow />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} formatter={(v: number, name: string) => [fmtNum(v, 0), name]} />
              <Scatter data={split.scatter} isAnimationActive={false}>
                {split.scatter.map((p, i) => (
                  <Cell key={i} fill={colorOf.get(p.c) ?? '#2196f3'} fillOpacity={0.55} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-3 mt-2">
            {split.classes.map(c => (
              <span key={c.id} className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: colorOf.get(c.id) }} />{c.name}
              </span>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

/* --------------------------- similarity tab --------------------------- */

function SimilarityTab({ datasetId, removeKeys, setRemoveKeys }: {
  datasetId: string
  removeKeys: Set<string>
  setRemoveKeys: (fn: (prev: Set<string>) => Set<string> | Set<string>) => void
}) {
  const [method, setMethod] = useState<'phash' | 'cnn'>('phash')
  const [threshold, setThreshold] = useState(6)
  const [annotationAware, setAnnotationAware] = useState(true)
  const [status, setStatus] = useState<SimilarityStatus | null>(null)
  const [page, setPage] = useState(0)
  const [busy, setBusy] = useState(false)
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const fetchStatus = useCallback(async (m: 'phash' | 'cnn', t: number, aa: boolean = annotationAware) => {
    try {
      const res = await fetch(`/api/datasets/analysis/similarity?datasetId=${encodeURIComponent(datasetId)}&method=${m}&threshold=${t}&annotationAware=${aa}`)
      const json = await res.json()
      if (json.success) setStatus(json.data)
      return json.data as SimilarityStatus
    } catch { return null }
  }, [datasetId])

  // Load existing status when method/dataset changes.
  useEffect(() => {
    setStatus(null); setPage(0)
    const t = method === 'phash' ? 6 : 0.95
    setThreshold(t)
    fetchStatus(method, t)
  }, [datasetId, method, fetchStatus])

  // Poll while running.
  useEffect(() => {
    if (status?.status !== 'running') {
      if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null }
      return
    }
    if (!pollRef.current) {
      pollRef.current = setInterval(() => { fetchStatus(method, threshold) }, 1500)
    }
    return () => { if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null } }
  }, [status?.status, method, threshold, fetchStatus])

  const run = async (force: boolean) => {
    setBusy(true)
    try {
      await fetch('/api/datasets/analysis/similarity', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId, method, force }),
      })
      await fetchStatus(method, threshold)
    } finally { setBusy(false) }
  }

  // Re-group when the threshold slider or the annotation toggle settles.
  useEffect(() => {
    if (status?.status !== 'done') return
    const t = setTimeout(() => fetchStatus(method, threshold, annotationAware), 300)
    return () => clearTimeout(t)
  }, [threshold, annotationAware])

  const result = status?.result
  const groups = result?.groups ?? []
  const shown = groups.slice(0, (page + 1) * 20)

  const toggleKey = (key: string, on: boolean) => {
    setRemoveKeys(prev => { const next = new Set(prev); if (on) next.add(key); else next.delete(key); return next })
  }
  const selectSuggested = () => {
    if (!result) return
    setRemoveKeys(prev => new Set([...prev, ...result.suggestedRemoveKeys]))
  }

  return (
    <div className="space-y-6 mt-4">
      <Card>
        <CardHeader><CardTitle className="text-base">Near-duplicate detection</CardTitle>
          <CardDescription>
            pHash is fast and catches exact/near duplicates. CNN embeddings are slower but catch semantic duplicates.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-end gap-6">
            <div>
              <RadioGroup value={method} onValueChange={v => setMethod(v as 'phash' | 'cnn')} className="flex gap-4">
                <div className="flex items-center gap-2"><RadioGroupItem value="phash" id="m-phash" /><Label htmlFor="m-phash">pHash (fast)</Label></div>
                <div className="flex items-center gap-2"><RadioGroupItem value="cnn" id="m-cnn" /><Label htmlFor="m-cnn">CNN embeddings (deep)</Label></div>
              </RadioGroup>
              {method === 'cnn' && (
                <p className="text-xs text-muted-foreground mt-1">CNN groups are built per image leader and capped by the top-30 embedding neighbours.</p>
              )}
            </div>
            <div className="w-[260px]">
              <Label className="text-xs text-muted-foreground">
                {method === 'phash' ? `Max Hamming distance: ${threshold}` : `Min cosine similarity: ${threshold.toFixed(3)}`}
              </Label>
              {method === 'phash'
                ? <Slider value={[threshold]} onValueChange={([v]) => setThreshold(v)} min={0} max={16} step={1} />
                : <Slider value={[threshold]} onValueChange={([v]) => setThreshold(v)} min={0.85} max={0.999} step={0.001} />}
            </div>
            <div className="w-[260px]">
              <label className="flex items-center gap-2 text-xs cursor-pointer">
                <Checkbox checked={annotationAware} onCheckedChange={v => setAnnotationAware(v === true)} />
                Only treat as duplicates when annotations also match
              </label>
              <p className="text-[11px] text-muted-foreground mt-1">Same classes and overlapping boxes (IoU ≥ 0.5) — avoids flagging visually similar images whose defects differ.</p>
            </div>
            <div className="flex gap-2">
              <Button onClick={() => run(false)} disabled={busy || status?.status === 'running'}>
                <Play className="w-4 h-4 mr-1" /> {status?.status === 'done' ? 'Run again' : 'Run'}
              </Button>
              {status?.status === 'done' && (
                <Button variant="outline" onClick={() => run(true)} disabled={busy}>Recompute</Button>
              )}
            </div>
          </div>

          {status?.status === 'running' && (
            <div className="space-y-1">
              <Progress value={status.total ? (status.processed / status.total) * 100 : 0} />
              <div className="text-xs text-muted-foreground">{status.processed} / {status.total} images…</div>
            </div>
          )}
          {status?.status === 'error' && <div className="text-sm text-destructive">{status.error}</div>}
          {status?.status === 'idle' && <div className="text-sm text-muted-foreground">Not computed yet — press Run.</div>}

          {result && (
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <Badge variant="secondary">{result.groupCount} groups</Badge>
              <Badge variant="secondary">{result.imagesInGroups} images in groups</Badge>
              {result.crossSplitGroups > 0 && <Badge variant="destructive">{result.crossSplitGroups} cross-split (train↔val leakage)</Badge>}
              {result.failed > 0 && <Badge variant="outline">{result.failed} unreadable</Badge>}
              {status?.cached && <Badge variant="outline">cached</Badge>}
              <div className="flex gap-2 ml-auto">
                <Button size="sm" variant="outline" onClick={selectSuggested}>Select all suggested</Button>
                <Button size="sm" variant="ghost" onClick={() => setRemoveKeys(() => new Set())}>Clear</Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {shown.map(g => (
        <GroupCard key={g.id} group={g} method={method} removeKeys={removeKeys} toggleKey={toggleKey} />
      ))}
      {groups.length > shown.length && (
        <Button variant="outline" className="w-full" onClick={() => setPage(p => p + 1)}>
          Show more ({shown.length} / {groups.length} groups)
        </Button>
      )}
    </div>
  )
}

function GroupCard({ group, method, removeKeys, toggleKey }: {
  group: SimilarityGroup; method: 'phash' | 'cnn'
  removeKeys: Set<string>; toggleKey: (key: string, on: boolean) => void
}) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex items-center gap-2">
          <CardTitle className="text-sm">Group {group.id} — {group.memberCount} images</CardTitle>
          {group.crossSplit && <Badge variant="destructive" className="text-xs">cross-split</Badge>}
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
          {group.members.map(m => (
            <MemberThumb key={m.key} member={m} method={method}
              isKeeper={m.key === group.keeperKey}
              marked={removeKeys.has(m.key)}
              onToggle={on => toggleKey(m.key, on)} />
          ))}
          {group.memberCount > group.members.length && (
            <div className="flex items-center justify-center text-xs text-muted-foreground border rounded-md aspect-square">
              +{group.memberCount - group.members.length} more
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

function MemberThumb({ member, method, isKeeper, marked, onToggle }: {
  member: SimilarityMember; method: 'phash' | 'cnn'; isKeeper: boolean
  marked: boolean; onToggle: (on: boolean) => void
}) {
  return (
    <div className={`border rounded-md overflow-hidden ${marked ? 'ring-2 ring-amber-500' : ''}`}>
      <div className="relative aspect-square bg-muted">
        {/* thumbnails come from the local API; next/image adds no value here */}
        <img
          src={`/api/datasets/image?path=${encodeURIComponent(member.path)}&thumb=192`}
          alt={member.fileName}
          loading="lazy"
          className="w-full h-full object-cover"
        />
        <Badge className="absolute top-1 left-1 text-[10px] px-1" variant={member.split === 'val' ? 'default' : 'secondary'}>
          {member.split}
        </Badge>
        {isKeeper && <Badge className="absolute top-1 right-1 text-[10px] px-1 bg-emerald-600">keep</Badge>}
      </div>
      <div className="p-1.5 space-y-1">
        <div className="text-[10px] truncate" title={member.fileName}>{member.fileName}</div>
        <div className="text-[10px] text-muted-foreground">
          {member.annotations} ann. · {member.classNames.slice(0, 2).join(', ')}{member.classNames.length > 2 ? '…' : ''}
          {!isKeeper && <> · {method === 'phash' ? `d=${member.score}` : `sim=${member.score.toFixed(3)}`}</>}
        </div>
        {!isKeeper && (
          <label className="flex items-center gap-1.5 text-[10px] cursor-pointer">
            <Checkbox checked={marked} onCheckedChange={v => onToggle(v === true)} className="w-3.5 h-3.5" />
            remove
          </label>
        )}
      </div>
    </div>
  )
}

/* --------------------------- optimize tab --------------------------- */

interface OptimizePreview {
  summary: OptimizePlan['summary']
  totals: OptimizePlan['totals']
  removedByReason: Record<string, number>
  removedCount: number
  syntheticCount: number
  syntheticByKind: { oversample: number; copypaste: number }
  warnings: string[]
}
interface SampleItem {
  path: string; kind: string
  boxes: { x: number; y: number; w: number; h: number; c: number }[]
  width: number; height: number
}
interface OptimizeTaskState {
  status: 'running' | 'done' | 'error'
  processed: number; total: number; error?: string
  dataset?: { id: string; name: string }
}

const GEO_TRANSFORMS = ['hflip', 'vflip', 'rot90', 'rot180', 'rot270'] as const
const PHOTO_TRANSFORMS = ['brightness', 'contrast', 'noise', 'blur'] as const

function NumField({ label, value, onChange, min, max, step, className }: {
  label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; className?: string
}) {
  return (
    <label className={'flex items-center gap-2 text-xs ' + (className ?? '')}>
      <span className="text-muted-foreground whitespace-nowrap">{label}</span>
      <Input type="number" value={value} min={min} max={max} step={step}
        onChange={e => onChange(Number(e.target.value))} className="h-7 w-24 text-xs" />
    </label>
  )
}

function ClassMultiSelect({ classes, selected, onChange, disabledNote }: {
  classes: ClassStat[]; selected: Set<number>; onChange: (s: Set<number>) => void; disabledNote?: string
}) {
  return (
    <div className="flex flex-wrap gap-2">
      {classes.map(c => (
        <label key={c.id} className="flex items-center gap-1.5 text-xs border rounded px-2 py-1 cursor-pointer">
          <Checkbox
            checked={selected.has(c.id)}
            onCheckedChange={v => {
              const next = new Set(selected)
              if (v === true) next.add(c.id); else next.delete(c.id)
              onChange(next)
            }}
          />
          {c.name}
        </label>
      ))}
      {disabledNote && <span className="text-[11px] text-muted-foreground self-center">{disabledNote}</span>}
    </div>
  )
}

function OptimizeTab({ data, removeKeys }: { data: AnalysisData; removeKeys: Set<string> }) {
  const classes = data.train.classes
  const medianInstances = useMemo(() => {
    const inst = classes.map(c => c.instances).filter(n => n > 0).sort((a, b) => a - b)
    return inst.length ? inst[Math.floor(inst.length / 2)] : 100
  }, [classes])

  const [undersample, setUndersample] = useState({ enabled: false, maxInstancesPerClass: medianInstances, maxBackgroundImages: null as number | null })
  const [oversample, setOversample] = useState({ enabled: false, targetInstancesPerClass: medianInstances, classIds: [] as number[], maxCopiesPerImage: 2, transforms: ['hflip', 'vflip', 'brightness', 'contrast'] as string[] })
  const [copyPaste, setCopyPaste] = useState({ enabled: false, classIds: [] as number[], targetInstancesPerClass: medianInstances, maxPastesPerImage: 2, placement: 'original' as 'original' | 'random', jitter: 0.1, feather: 0.15, scaleRange: [0.9, 1.1] as [number, number], hflipProb: 0.5, destination: 'background' as 'background' | 'any', contextPad: 4, matchBrightness: true })
  const [seed, setSeed] = useState(42)
  const [name, setName] = useState(data.dataset.name + '_optimized')
  const [preview, setPreview] = useState<OptimizePreview | null>(null)
  const [previewKey, setPreviewKey] = useState<string | null>(null)
  const [samples, setSamples] = useState<SampleItem[]>([])
  const [task, setTask] = useState<OptimizeTaskState | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const options: OptimizeOptions = useMemo(() => ({
    removeKeys: [...removeKeys],
    undersample, oversample: { ...oversample, transforms: oversample.transforms as OptimizeOptions['oversample']['transforms'] },
    copyPaste, seed,
  }), [removeKeys, undersample, oversample, copyPaste, seed])
  const optionsKey = useMemo(() => JSON.stringify({ options: { ...options, removeKeys: [...removeKeys].sort() } }), [options, removeKeys])

  const post = async (body: Record<string, unknown>) => {
    const res = await fetch('/api/datasets/analysis/optimize', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    })
    const json = await res.json()
    if (!json.success) throw new Error(json.error || 'Request failed')
    return json.data
  }

  const doPreview = async () => {
    setBusy(true); setError(null)
    try {
      const plan = await post({ action: 'preview', datasetId: data.dataset.id, options })
      setPreview(plan); setPreviewKey(optionsKey)
    } catch (e) { setError(e instanceof Error ? e.message : 'Preview failed') }
    finally { setBusy(false) }
  }

  const doSample = async () => {
    setBusy(true); setError(null)
    try {
      const res = await post({ action: 'sample', datasetId: data.dataset.id, options })
      setSamples(res.samples)
    } catch (e) { setError(e instanceof Error ? e.message : 'Sample failed') }
    finally { setBusy(false) }
  }

  const doCreate = async () => {
    setBusy(true); setError(null)
    try {
      const res = await post({ action: 'create', datasetId: data.dataset.id, name, options })
      setTask({ status: 'running', processed: 0, total: 1 })
      pollRef.current = setInterval(async () => {
        const g = await fetch('/api/datasets/analysis/optimize?taskId=' + encodeURIComponent(res.taskId)).then(r => r.json())
        if (g.success) setTask(g.data)
      }, 1500)
    } catch (e) { setError(e instanceof Error ? e.message : 'Create failed') }
    finally { setBusy(false) }
  }
  useEffect(() => {
    if (task?.status === 'running') return
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null }
  }, [task?.status])
  useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current) }, [])

  const trainRemove = [...removeKeys].filter(k => k.startsWith('train/')).length
  const valRemove = removeKeys.size - trainRemove

  const Section = ({ title, enabled, onToggle, children, hint }: { title: string; enabled: boolean; onToggle: (v: boolean) => void; children: React.ReactNode; hint?: string }) => (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <CardTitle className="text-base">{title}</CardTitle>
          <Switch checked={enabled} onCheckedChange={onToggle} />
        </div>
        {hint && <CardDescription>{hint}</CardDescription>}
      </CardHeader>
      {enabled && <CardContent className="space-y-3">{children}</CardContent>}
    </Card>
  )

  return (
    <div className="space-y-6 mt-4">
      <Card>
        <CardHeader className="pb-2"><CardTitle className="text-base">Remove marked images</CardTitle>
          <CardDescription>Images marked for removal in the Similarity tab. The val split is only affected by explicit marks.</CardDescription>
        </CardHeader>
        <CardContent className="text-sm">
          {removeKeys.size
            ? <span className="font-medium text-amber-600">{removeKeys.size} images marked ({trainRemove} train / {valRemove} val)</span>
            : <span className="text-muted-foreground">None — mark duplicates in the Similarity tab first.</span>}
        </CardContent>
      </Card>

      <Section title="Undersample majority classes" enabled={undersample.enabled} onToggle={v => setUndersample(s => ({ ...s, enabled: v }))}
        hint="Randomly drops train images whose classes are ALL over the cap; images containing a rare class are never dropped.">
        <div className="flex flex-wrap gap-4">
          <NumField label="Max instances / class" value={undersample.maxInstancesPerClass} min={1} onChange={v => setUndersample(s => ({ ...s, maxInstancesPerClass: Math.max(1, Math.floor(v)) }))} />
          <label className="flex items-center gap-2 text-xs">
            <Checkbox checked={undersample.maxBackgroundImages != null}
              onCheckedChange={v => setUndersample(s => ({ ...s, maxBackgroundImages: v === true ? 0 : null }))} />
            Cap background images at
          </label>
          {undersample.maxBackgroundImages != null && (
            <NumField label="" value={undersample.maxBackgroundImages} min={0} onChange={v => setUndersample(s => ({ ...s, maxBackgroundImages: Math.max(0, Math.floor(v)) }))} />
          )}
        </div>
      </Section>

      <Section title="Oversample minority classes" enabled={oversample.enabled} onToggle={v => setOversample(s => ({ ...s, enabled: v }))}
        hint="Copies train images containing underrepresented classes with random transforms. Flips/rotations must be valid for the product's orientation.">
        <div className="flex flex-wrap gap-4">
          <NumField label="Target instances / class" value={oversample.targetInstancesPerClass} min={1} onChange={v => setOversample(s => ({ ...s, targetInstancesPerClass: Math.max(1, Math.floor(v)) }))} />
          <NumField label="Max copies / image" value={oversample.maxCopiesPerImage} min={1} max={10} onChange={v => setOversample(s => ({ ...s, maxCopiesPerImage: Math.min(10, Math.max(1, Math.floor(v))) }))} />
        </div>
        <div>
          <div className="text-xs text-muted-foreground mb-1">Classes (empty = all below target)</div>
          <ClassMultiSelect classes={classes} selected={new Set(oversample.classIds)} onChange={s => setOversample(o => ({ ...o, classIds: [...s] }))} />
        </div>
        <div>
          <div className="text-xs text-muted-foreground mb-1">Transforms</div>
          <div className="flex flex-wrap gap-2">
            {[...GEO_TRANSFORMS, ...PHOTO_TRANSFORMS].map(t => (
              <label key={t} className="flex items-center gap-1.5 text-xs border rounded px-2 py-1 cursor-pointer">
                <Checkbox checked={oversample.transforms.includes(t)}
                  onCheckedChange={v => setOversample(s => ({ ...s, transforms: v === true ? [...s.transforms, t] : s.transforms.filter(x => x !== t) }))} />
                {t}
              </label>
            ))}
          </div>
        </div>
      </Section>

      <Section title="Defect copy-paste" enabled={copyPaste.enabled} onToggle={v => setCopyPaste(s => ({ ...s, enabled: v }))}
        hint="Cuts defect patches (with context pad + feathered edges) and pastes them onto other train images.">
        <div>
          <div className="text-xs text-muted-foreground mb-1">Classes (empty = all below target)</div>
          <ClassMultiSelect classes={classes} selected={new Set(copyPaste.classIds)} onChange={s => setCopyPaste(o => ({ ...o, classIds: [...s] }))} />
        </div>
        <div className="flex flex-wrap gap-4">
          <NumField label="Target instances / class" value={copyPaste.targetInstancesPerClass} min={1} onChange={v => setCopyPaste(s => ({ ...s, targetInstancesPerClass: Math.max(1, Math.floor(v)) }))} />
          <NumField label="Max pastes / image" value={copyPaste.maxPastesPerImage} min={1} max={5} onChange={v => setCopyPaste(s => ({ ...s, maxPastesPerImage: Math.min(5, Math.max(1, Math.floor(v))) }))} />
          <NumField label="Jitter" value={copyPaste.jitter} min={0} max={0.5} step={0.05} onChange={v => setCopyPaste(s => ({ ...s, jitter: Math.min(0.5, Math.max(0, v)) }))} />
          <NumField label="Feather" value={copyPaste.feather} min={0} max={0.5} step={0.05} onChange={v => setCopyPaste(s => ({ ...s, feather: Math.min(0.5, Math.max(0, v)) }))} />
          <NumField label="Context pad px" value={copyPaste.contextPad} min={0} max={32} onChange={v => setCopyPaste(s => ({ ...s, contextPad: Math.min(32, Math.max(0, Math.floor(v))) }))} />
          <NumField label="Flip prob." value={copyPaste.hflipProb} min={0} max={1} step={0.1} onChange={v => setCopyPaste(s => ({ ...s, hflipProb: Math.min(1, Math.max(0, v)) }))} />
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 text-xs">
            <span className="text-muted-foreground">Scale</span>
            <Input type="number" value={copyPaste.scaleRange[0]} min={0.5} max={2} step={0.05} className="h-7 w-20 text-xs"
              onChange={e => setCopyPaste(s => ({ ...s, scaleRange: [Number(e.target.value), s.scaleRange[1]] }))} />
            <span>–</span>
            <Input type="number" value={copyPaste.scaleRange[1]} min={0.5} max={2} step={0.05} className="h-7 w-20 text-xs"
              onChange={e => setCopyPaste(s => ({ ...s, scaleRange: [s.scaleRange[0], Number(e.target.value)] }))} />
          </div>
          <label className="flex items-center gap-2 text-xs">
            <span className="text-muted-foreground">Placement</span>
            <Select value={copyPaste.placement} onValueChange={v => setCopyPaste(s => ({ ...s, placement: v as 'original' | 'random' }))}>
              <SelectTrigger className="h-7 w-[120px] text-xs"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="original">original ±jitter</SelectItem>
                <SelectItem value="random">random</SelectItem>
              </SelectContent>
            </Select>
          </label>
          <label className="flex items-center gap-2 text-xs">
            <span className="text-muted-foreground">Destination</span>
            <Select value={copyPaste.destination} onValueChange={v => setCopyPaste(s => ({ ...s, destination: v as 'background' | 'any' }))}>
              <SelectTrigger className="h-7 w-[130px] text-xs"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="background">background only</SelectItem>
                <SelectItem value="any">any image</SelectItem>
              </SelectContent>
            </Select>
          </label>
          <label className="flex items-center gap-1.5 text-xs cursor-pointer">
            <Checkbox checked={copyPaste.matchBrightness} onCheckedChange={v => setCopyPaste(s => ({ ...s, matchBrightness: v === true }))} />
            match brightness
          </label>
        </div>
      </Section>

      <Card>
        <CardHeader className="pb-2"><CardTitle className="text-base">Run</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-end gap-4">
            <NumField label="Seed" value={seed} min={0} onChange={v => setSeed(Math.max(0, Math.floor(v)))} />
            <label className="flex items-center gap-2 text-xs">
              <span className="text-muted-foreground">Output name</span>
              <Input value={name} onChange={e => setName(e.target.value)} className="h-7 w-[280px] text-xs" />
            </label>
            <div className="flex gap-2">
              <Button variant="outline" onClick={doPreview} disabled={busy || task?.status === 'running'}>Preview</Button>
              <Button variant="outline" onClick={doSample} disabled={busy || task?.status === 'running' || (!oversample.enabled && !copyPaste.enabled)}>Render samples</Button>
              <Button onClick={doCreate} disabled={busy || task?.status === 'running' || !name.trim() || previewKey !== optionsKey}
                title={previewKey !== optionsKey ? 'Preview the current options first' : undefined}>
                Create optimized dataset
              </Button>
            </div>
          </div>
          {previewKey !== optionsKey && preview && (
            <div className="text-xs text-amber-600">Options changed since the last preview — preview again to enable Create.</div>
          )}
          {error && <div className="text-sm text-destructive">{error}</div>}
          {task?.status === 'running' && (
            <div className="space-y-1">
              <Progress value={task.total ? (task.processed / task.total) * 100 : 0} />
              <div className="text-xs text-muted-foreground">{task.processed} / {task.total} images…</div>
            </div>
          )}
          {task?.status === 'error' && <div className="text-sm text-destructive">{task.error}</div>}
          {task?.status === 'done' && (
            <div className="text-sm flex items-center gap-3">
              <span className="text-emerald-600 font-medium">Dataset "{task.dataset?.name}" created.</span>
              <Button size="sm" variant="outline" onClick={() => window.dispatchEvent(new CustomEvent('autotrain:navigate', { detail: 'datasets' }))}>
                Open in Datasets
              </Button>
            </div>
          )}
        </CardContent>
      </Card>

      {preview && (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-base">Preview — train split, instances per class</CardTitle>
            <CardDescription>
              {preview.totals.trainImagesBefore} → {preview.totals.trainImagesAfter} train images
              ({preview.syntheticCount} synthetic: {preview.syntheticByKind.oversample} oversample / {preview.syntheticByKind.copypaste} copy-paste),
              val {preview.totals.valImagesBefore} → {preview.totals.valImagesAfter},
              removed: {Object.entries(preview.removedByReason).map(([k, v]) => v + ' ' + k).join(', ') || 'none'}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <ChartContainer config={chartConfig} className="h-[260px] w-full aspect-auto">
              <BarChart data={preview.summary.train.map(c => ({ name: c.name, before: c.before.instances, after: c.after.instances }))} margin={{ bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis dataKey="name" className="text-xs" interval={0} angle={-35} textAnchor="end" height={60} />
                <YAxis className="text-xs" allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="before" name="Before" fill="#9e9e9e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="after" name="After" fill="#4caf50" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ChartContainer>
            {preview.warnings.length > 0 && (
              <div className="space-y-1">
                {preview.warnings.map((w, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs rounded-md p-2 bg-amber-500/10 text-amber-700 dark:text-amber-400">
                    <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />{w}
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {samples.length > 0 && (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-base">Sampled synthetic images</CardTitle></CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              {samples.map((s, i) => (
                <div key={i} className="border rounded-md overflow-hidden">
                  <div className="relative aspect-square bg-muted">
                    {/* thumbnails via the local image API */}
                    <img src={'/api/datasets/image?path=' + encodeURIComponent(s.path) + '&thumb=512'} alt={s.kind} className="w-full h-full object-contain" />
                    <svg viewBox={'0 0 ' + s.width + ' ' + s.height} className="absolute inset-0 w-full h-full" preserveAspectRatio="xMidYMid meet">
                      {s.boxes.map((b, j) => (
                        <rect key={j} x={b.x} y={b.y} width={b.w} height={b.h}
                          fill="rgba(244,67,54,0.15)" stroke="#f44336" strokeWidth={Math.max(2, s.width / 400)} />
                      ))}
                    </svg>
                    <Badge className="absolute top-1 left-1 text-[10px] px-1" variant="secondary">{s.kind}</Badge>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
