'use client'

/**
 * Pixel-mask segmentation editor — the web port of tools/napari_seg/annotate.py.
 *
 * The mask is a w*h Uint8Array whose value IS the class id (0 = _background_,
 * 255 = __ignore__). Masks persist server-side as 8-bit paletted PNGs next to
 * the project JSON (<uuid>.masks/<sha1(name)>.png), so a dataset import and
 * `annotate.py --out` interoperate with what is painted here.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { toast } from '@/hooks/use-toast'
import { useUploadManager } from '@/contexts/upload-manager'
import {
  Brush, Download, Eraser, Hexagon, PaintBucket, Pipette,
  Save, Trash2, Undo2, Redo2, UploadCloud, ZoomIn, ZoomOut,
} from 'lucide-react'
import {
  IGNORE_INDEX, IGNORE_NAME, fillPolygon, floodFill,
  isIdentityRemap, labelStats, newSegProject, parseClassNamesTxt, remapLabels,
  segPalette, segProjectSchema, strokeLine, templateRemap,
  type SegImage, type SegProject,
} from '@/lib/segmentation-annotations'
import { TemplateEditor } from '@/components/annotation/template-editor'
import { report } from '@/components/pages/annotation'

type Asset = { url: string; width: number; height: number }
type Tool = 'brush' | 'eraser' | 'fill' | 'picker' | 'polygon'
type Patch = { x: number; y: number; w: number; h: number; before: Uint8Array; after: Uint8Array }

const selectClass = 'h-9 w-full rounded-md border bg-background px-2 text-sm'
const splitNames = { unassigned: 'Unassigned', train: 'Train', val: 'Val', test: 'Test' }
const clampZoom = (v: number) => Math.min(20, Math.max(0.02, v))
const UNDO_CAP = 256 * 1024 * 1024

const download = (name: string, value: unknown) => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a'); a.href = url; a.download = name; a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
const stem = (name: string) => name.split('/').pop()!.replace(/\.[^.]+$/, '')

export function SegmentationEditor({ openSignal, onSaved }: {
  /** Tells the editor to load a saved set (id) or reset to a blank set (null); `n` re-triggers. */
  openSignal: { id: string | null; n: number } | null
  onSaved: () => void
}) {
  const { startBrowserUpload } = useUploadManager()
  const [project, setProject] = useState<SegProject>(newSegProject)
  const projectRef = useRef(project)
  const [saved, setSaved] = useState<SegProject | null>(null)
  const savedRef = useRef(saved)
  /** setProject + keep the ref in sync so async flows see the latest value. */
  function commitProject(next: SegProject) { projectRef.current = next; setProject(next) }
  function commitSaved(next: SegProject | null) { savedRef.current = next; setSaved(next) }
  const dirtyProject = project !== saved && project.images.length > 0
  const [index, setIndex] = useState(0)
  const image = project.images[Math.max(0, Math.min(index, project.images.length - 1))]
  const [assets, setAssets] = useState<Record<string, Asset>>({})
  const assetsRef = useRef(assets)
  const localFiles = useRef(new Map<string, File>())
  const linkedTopFolder = useRef<string | null>(null)
  const [setMeta, setSetMeta] = useState<{ imageFolder?: string; imagesRoot?: string } | null>(null)
  const [maskNames, setMaskNames] = useState<Set<string>>(new Set())
  const [mask, setMask] = useState<Uint8Array | null>(null)
  const maskDirty = useRef(false)
  const [maskEdited, setMaskEdited] = useState(false)
  const [tool, setTool] = useState<Tool>('brush')
  const [classId, setClassId] = useState(1)
  const [brush, setBrush] = useState(12)
  const [preserve, setPreserve] = useState(false)
  const [opacity, setOpacity] = useState(0.5)
  const [outline, setOutline] = useState(false)
  const [showMask, setShowMask] = useState(true)
  const [keepZoom, setKeepZoom] = useState(true)
  const [zoom, setZoom] = useState(1)
  const zoomRef = useRef(1)
  const zoomAnchor = useRef<{ px: number; py: number; ox: number; oy: number } | null>(null)
  const [busy, setBusy] = useState(false)
  const [polygon, setPolygon] = useState<{ x: number; y: number }[]>([])
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null)
  const pan = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  const spaceDown = useRef(false)
  const stroke = useRef<{ last: { x: number; y: number }; patch: Patch | null } | null>(null)
  const undoStack = useRef<Patch[]>([])
  const redoStack = useRef<Patch[]>([])
  const undoBytes = useRef(0)
  const viewport = useRef<HTMLDivElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const maskCanvas = useRef<HTMLCanvasElement | null>(null)
  const maskImage = useRef<ImageData | null>(null)
  const [showHelp, setShowHelp] = useState(false)
  const [templateOpen, setTemplateOpen] = useState(false)
  const [statsOpen, setStatsOpen] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [uploadFolder, setUploadFolder] = useState('')
  const [importOverwrite, setImportOverwrite] = useState(false)
  const [deletedPixelsTo, setDeletedPixelsTo] = useState<0 | 255>(0)
  const [status, setStatus] = useState('')
  const palette = segPalette(project.classes.length)
  const asset = image && assets[image.name]

  useEffect(() => { assetsRef.current = assets }, [assets])
  // commitProject covers the async paths; this keeps the ref in sync for the
  // plain setProject calls in the UI (name, split, group, reviewed edits).
  useEffect(() => { projectRef.current = project }, [project])
  useEffect(() => { savedRef.current = saved }, [saved])
  useEffect(() => () => Object.values(assetsRef.current).forEach(a => { if (a.url.startsWith('blob:')) URL.revokeObjectURL(a.url) }), [])
  useEffect(() => {
    if (!dirtyProject && !maskDirty.current) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirtyProject, maskEdited])

  // -- mask buffer & rendering ------------------------------------------- //

  /** Rebuild the overlay ImageData for a rect (or the whole mask). */
  const paint = useCallback((buf: Uint8Array, rect?: { x: number; y: number; w: number; h: number }) => {
    const canvas = maskCanvas.current
    const img = maskImage.current
    if (!canvas || !img || !image) return
    const { width, height } = image
    const r = rect ?? { x: 0, y: 0, w: width, h: height }
    for (let y = r.y; y < r.y + r.h; y++) {
      for (let x = r.x; x < r.x + r.w; x++) {
        const i = y * width + x
        const v = buf[i]
        const o = i * 4
        if (v === 0) { img.data[o + 3] = 0; continue }
        if (outline) {
          const edge = (x > 0 && buf[i - 1] !== v) || (x < width - 1 && buf[i + 1] !== v) ||
            (y > 0 && buf[i - width] !== v) || (y < height - 1 && buf[i + width] !== v)
          if (!edge) { img.data[o + 3] = 0; continue }
        }
        const c = palette[v] ?? [255, 0, 255]
        img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255
      }
    }
    const ctx = canvas.getContext('2d')!
    ctx.putImageData(img, 0, 0, r.x, r.y, r.w, r.h)
  }, [image, outline, palette])

  const redraw = useCallback((buf: Uint8Array) => {
    if (!image) return
    if (!maskCanvas.current) { maskCanvas.current = document.createElement('canvas') }
    const canvas = maskCanvas.current
    if (canvas.width !== image.width || canvas.height !== image.height) {
      canvas.width = image.width; canvas.height = image.height
      maskImage.current = canvas.getContext('2d')!.createImageData(image.width, image.height)
    }
    paint(buf)
    // Composite onto the visible overlay (kept separate so toggling opacity is free).
    const out = overlay.current?.getContext('2d')
    if (out && overlay.current) {
      out.clearRect(0, 0, overlay.current.width, overlay.current.height)
      out.drawImage(canvas, 0, 0)
    }
  }, [image, paint])

  useEffect(() => { if (mask) redraw(mask) }, [mask, redraw, outline])

  /** Load (or create) the mask buffer for the current image. */
  const loadMask = useCallback(async (img: SegImage) => {
    try {
      const response = await fetch(`/api/annotation/projects/${project.id}/masks?name=${encodeURIComponent(img.name)}`)
      if (!response.ok) {
        const fresh = new Uint8Array(img.width * img.height)
        setMask(fresh); maskDirty.current = false; setMaskEdited(false)
        undoStack.current = []; redoStack.current = []; undoBytes.current = 0
        requestAnimationFrame(() => redraw(fresh))
        return
      }
      const w = Number(response.headers.get('x-mask-width'))
      const h = Number(response.headers.get('x-mask-height'))
      const buf = new Uint8Array(await response.arrayBuffer())
      if (w !== img.width || h !== img.height || buf.length !== w * h) throw new Error('Stored mask dimensions do not match the image')
      setMask(buf); maskDirty.current = false; setMaskEdited(false)
      undoStack.current = []; redoStack.current = []; undoBytes.current = 0
      requestAnimationFrame(() => redraw(buf))
    } catch (error) { report(error) }
  }, [project.id, redraw])

  // -- persistence --------------------------------------------------------- //

  async function saveProjectFor(next: SegProject): Promise<boolean> {
    try {
      const response = await fetch('/api/annotation/projects', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(segProjectSchema.parse(next)),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Save failed')
      commitSaved(next)
      onSaved()
      return true
    } catch (error) { report(error); return false }
  }

  const saveProject = (): Promise<boolean> => saveProjectFor(projectRef.current)

  /** Push the in-memory mask to the server (gzip when CompressionStream exists). */
  async function saveMask(markReviewed: boolean): Promise<boolean> {
    if (!image || !mask) return false
    if (projectRef.current !== savedRef.current) {
      if (!await saveProject()) return false
    }
    try {
      let body: BodyInit = mask.slice().buffer
      const headers: Record<string, string> = {}
      if (typeof CompressionStream === 'function') {
        const stream = new Blob([mask.slice()]).stream().pipeThrough(new CompressionStream('gzip'))
        body = await new Response(stream).arrayBuffer()
        headers['X-Mask-Encoding'] = 'gzip'
      }
      const response = await fetch(`/api/annotation/projects/${projectRef.current.id}/masks?name=${encodeURIComponent(image.name)}`, {
        method: 'PUT', headers, body,
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(result.error || 'Mask save failed')
      maskDirty.current = false
      setMaskEdited(false)
      setMaskNames(prev => new Set(prev).add(image.name))
      if (markReviewed) {
        const current = projectRef.current
        const next = { ...current, images: current.images.map(i => i.name === image.name ? { ...i, reviewed: true, source: 'manual' as const } : i) }
        commitProject(next)
        await saveProjectFor(next)
      }
      return true
    } catch (error) { report(error); return false }
  }

  async function saveAll(): Promise<boolean> {
    if (busy) return false
    setBusy(true)
    try {
      if (maskDirty.current) {
        // A saved hand-edit counts as reviewed, like the auto-save on navigation.
        if (!await saveMask(true)) return false
      }
      if (await saveProject()) {
        toast({ title: 'Set saved', description: 'Template, image list and current mask were saved to the server.' })
        return true
      }
      return false
    } finally { setBusy(false) }
  }

  // -- image loading -------------------------------------------------------- //

  async function loadFolder(files: File[]): Promise<SegProject | null> {
    if (!files.length) return projectRef.current
    setBusy(true)
    const loaded: Record<string, Asset> = {}
    try {
      const relative = (file: File) => file.webkitRelativePath ? file.webkitRelativePath.split('/').slice(1).join('/') : file.name
      const imageFiles = files.filter(f => /\.(png|jpe?g|bmp|webp)$/i.test(f.name))
      const fileMap = new Map<string, File>()
      let topFolder: string | null = null
      for (const file of imageFiles) {
        fileMap.set(relative(file), file)
        if (!topFolder && file.webkitRelativePath) topFolder = file.webkitRelativePath.split('/')[0] || null
      }
      const existing = new Map(projectRef.current.images.map(i => [i.name.toLowerCase(), i]))
      const records: SegImage[] = []
      for (const file of imageFiles) {
        const name = relative(file)
        if (Object.keys(loaded).some(k => k.toLowerCase() === name.toLowerCase())) throw new Error(`Duplicate file name: ${name}`)
        const url = URL.createObjectURL(file)
        const dims = await new Promise<{ width: number; height: number }>((resolve, reject) => {
          const el = new Image()
          el.onload = () => resolve({ width: el.naturalWidth, height: el.naturalHeight })
          el.onerror = () => reject(new Error(`Could not decode image: ${name}`))
          el.src = url
        })
        loaded[name] = { url, ...dims }
        const record = existing.get(name.toLowerCase())
        if (record && (record.width !== dims.width || record.height !== dims.height)) {
          throw new Error(`${name}: image dimensions differ from the saved annotation; mismatched images cannot be annotated`)
        }
        records.push(record ? { ...record, name } : {
          name, ...dims, reviewed: false, split: 'unassigned',
          group: name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '',
        })
      }
      if (!records.length) throw new Error('No PNG/JPEG/BMP/WebP images found')
      for (const old of projectRef.current.images) {
        if (!records.some(v => v.name.toLowerCase() === old.name.toLowerCase())) records.push(old)
      }
      records.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))
      const next = segProjectSchema.parse({ ...projectRef.current, images: records })
      Object.values(assetsRef.current).forEach(a => { if (a.url.startsWith('blob:')) URL.revokeObjectURL(a.url) })
      assetsRef.current = loaded
      setAssets(loaded)
      localFiles.current = fileMap
      linkedTopFolder.current = topFolder
      commitProject(next)
      setIndex(0)
      fit(records[0].width, records[0].height)
      toast({ title: 'Images loaded', description: `${records.length} images; existing records were kept.` })
      return next
    } catch (error) {
      Object.values(loaded).forEach(a => { if (a.url.startsWith('blob:')) URL.revokeObjectURL(a.url) })
      report(error)
      return null
    } finally { setBusy(false) }
  }

  /** Point the editor at the images previously uploaded for this set. */
  async function loadServerAssets(next: SegProject) {
    try {
      const response = await fetch(`/api/annotation/projects/${next.id}/images`)
      const result = await response.json()
      if (!response.ok || !result.success) return
      const names = new Set<string>(result.data.names)
      const loaded: Record<string, Asset> = {}
      for (const item of next.images) {
        if (names.has(item.name)) {
          loaded[item.name] = { url: `/api/annotation/projects/${next.id}/images?name=${encodeURIComponent(item.name)}`, width: item.width, height: item.height }
        }
      }
      if (!Object.keys(loaded).length) return
      Object.values(assetsRef.current).forEach(a => { if (a.url.startsWith('blob:')) URL.revokeObjectURL(a.url) })
      assetsRef.current = loaded
      setAssets(loaded)
      toast({ title: 'Images loaded from the server', description: `${Object.keys(loaded).length} images from the linked server folder.` })
    } catch { /* link stays valid; the user can still pick a local folder */ }
  }

  function loadProject(raw: unknown, meta?: { imageFolder?: string; imagesRoot?: string; maskNames?: string[] } | null): boolean {
    const next = segProjectSchema.parse(raw)
    if ((dirtyProject || maskDirty.current) && !window.confirm('The current set has unsaved changes. Open another set anyway?')) return false
    setPolygon([])
    Object.values(assetsRef.current).forEach(a => { if (a.url.startsWith('blob:')) URL.revokeObjectURL(a.url) })
    assetsRef.current = {}
    setAssets({})
    localFiles.current = new Map()
    linkedTopFolder.current = null
    setSetMeta(meta ?? null)
    setMaskNames(new Set(meta?.maskNames ?? []))
    commitProject(next)
    commitSaved(next)
    setIndex(0)
    setClassId(Math.min(1, next.classes.length - 1))
    if (meta?.imageFolder) {
      toast({ title: 'Set restored', description: 'Loading images from the linked server folder…' })
      void loadServerAssets(next)
    }
    return true
  }

  const opened = useRef(-1)
  useEffect(() => {
    if (!openSignal || openSignal.n === opened.current) return
    opened.current = openSignal.n
    const id = openSignal.id
    if (id === null) { loadProject(newSegProject()); return }
    void (async () => {
      try {
        const response = await fetch(`/api/annotation/projects?id=${encodeURIComponent(id)}`)
        const result = await response.json()
        if (!response.ok) throw new Error(result.error)
        loadProject(result.data, result.meta)
      } catch (error) { report(error) }
    })()
  }, [openSignal])

  // Load the mask whenever the current image (or its size) changes.
  const maskKey = image ? `${image.name}:${image.width}x${image.height}` : ''
  const loadedMaskKey = useRef('')
  useEffect(() => {
    if (!image || loadedMaskKey.current === maskKey) return
    loadedMaskKey.current = maskKey
    void loadMask(image)
  }, [maskKey, image, loadMask])

  // -- navigation / view ----------------------------------------------------- //

  function fit(width = image?.width, height = image?.height) {
    if (width && height && viewport.current) {
      commitZoom(Math.min((viewport.current.clientWidth - 24) / width, (viewport.current.clientHeight - 24) / height, 2))
      viewport.current.scrollTo(0, 0)
    }
  }
  function commitZoom(next: number) { zoomRef.current = next; setZoom(next) }
  function zoomBy(factor: number, ox?: number, oy?: number) {
    const el = viewport.current
    const current = zoomRef.current
    const next = clampZoom(current * factor)
    if (next === current) return
    if (el) {
      if (zoomAnchor.current) {
        el.scrollLeft = zoomAnchor.current.px * current - zoomAnchor.current.ox
        el.scrollTop = zoomAnchor.current.py * current - zoomAnchor.current.oy
        zoomAnchor.current = null
      }
      const x = ox ?? el.clientWidth / 2, y = oy ?? el.clientHeight / 2
      zoomAnchor.current = { px: (el.scrollLeft + x) / current, py: (el.scrollTop + y) / current, ox: x, oy: y }
    }
    commitZoom(next)
  }
  useLayoutEffect(() => {
    const anchor = zoomAnchor.current
    const el = viewport.current
    if (!anchor || !el) return
    el.scrollLeft = anchor.px * zoom - anchor.ox
    el.scrollTop = anchor.py * zoom - anchor.oy
    zoomAnchor.current = null
  }, [zoom])
  useEffect(() => {
    const el = viewport.current
    if (!el) return
    function wheel(event: WheelEvent) {
      if (!event.ctrlKey && !event.metaKey) return
      event.preventDefault()
      const rect = el!.getBoundingClientRect()
      zoomBy(Math.exp(-event.deltaY * 0.0015), event.clientX - rect.left, event.clientY - rect.top)
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  })

  const lastSize = useRef<{ w: number; h: number } | null>(null)
  async function navigate(next: number, save = true) {
    if (!project.images.length) return
    const target = Math.max(0, Math.min(project.images.length - 1, next))
    if (save && maskDirty.current) await saveMask(true)
    setPolygon([])
    setHover(null)
    // Keep zoom/scroll for same-size images (napari keep_view); refit otherwise.
    const dims = project.images[target]
    const keep = keepZoom && lastSize.current && lastSize.current.w === dims.width && lastSize.current.h === dims.height
    setIndex(target)
    lastSize.current = { w: dims.width, h: dims.height }
    if (!keep) requestAnimationFrame(() => fit(dims.width, dims.height))
  }

  // -- painting ------------------------------------------------------------- //

  function pushUndo(patch: Patch) {
    const bytes = patch.before.length + patch.after.length
    while (undoBytes.current + bytes > UNDO_CAP && undoStack.current.length) {
      const dropped = undoStack.current.shift()!
      undoBytes.current -= dropped.before.length + dropped.after.length
    }
    undoStack.current.push(patch)
    undoBytes.current += bytes
    redoStack.current = []
  }
  function snapshot(rect: { x: number; y: number; w: number; h: number }) {
    const before = new Uint8Array(rect.w * rect.h)
    for (let y = 0; y < rect.h; y++) before.set(mask!.subarray((rect.y + y) * image!.width + rect.x, (rect.y + y) * image!.width + rect.x + rect.w), y * rect.w)
    return before
  }
  function applyPatch(patch: Patch, side: 'before' | 'after') {
    if (!mask || !image) return
    for (let y = 0; y < patch.h; y++) mask.set(patch[side].subarray(y * patch.w, (y + 1) * patch.w), (patch.y + y) * image.width + patch.x)
    paint(mask, patch)
    maskDirty.current = true
    setMaskEdited(true)
  }
  function undo() {
    const patch = undoStack.current.pop()
    if (!patch || !mask) return
    undoBytes.current -= patch.before.length + patch.after.length
    redoStack.current.push(patch)
    applyPatch(patch, 'before')
  }
  function redo() {
    const patch = redoStack.current.pop()
    if (!patch || !mask) return
    undoStack.current.push(patch)
    undoBytes.current += patch.before.length + patch.after.length
    applyPatch(patch, 'after')
  }

  function coords(event: React.PointerEvent): { x: number; y: number } | null {
    const el = overlay.current
    if (!el || !image) return null
    const rect = el.getBoundingClientRect()
    return { x: (event.clientX - rect.left) / zoom, y: (event.clientY - rect.top) / zoom }
  }

  function pointerDown(event: React.PointerEvent<HTMLDivElement>) {
    if (!image || !asset || !mask || busy) return
    if (event.button === 1 || (event.button === 0 && (event.altKey || spaceDown.current))) {
      event.preventDefault()
      pan.current = { x: event.clientX, y: event.clientY, left: viewport.current!.scrollLeft, top: viewport.current!.scrollTop }
      event.currentTarget.setPointerCapture(event.pointerId)
      return
    }
    if (event.button !== 0) return
    const p = coords(event)
    if (!p || p.x < 0 || p.y < 0 || p.x >= image.width || p.y >= image.height) return
    const value = tool === 'eraser' ? 0 : classId
    if (tool === 'brush' || tool === 'eraser') {
      // Snapshot the stamp's bounding rect BEFORE painting so the stroke's
      // undo patch restores pre-stroke pixels.
      const region = {
        x: Math.max(0, Math.floor(p.x - brush)), y: Math.max(0, Math.floor(p.y - brush)),
        w: 0, h: 0,
      }
      region.w = Math.min(image.width - 1, Math.ceil(p.x + brush)) - region.x + 1
      region.h = Math.min(image.height - 1, Math.ceil(p.y + brush)) - region.y + 1
      const before = snapshot(region)
      const dirty = strokeLine(mask, image.width, image.height, p.x, p.y, p.x, p.y, brush, value, preserve)
      stroke.current = { last: p, patch: dirty ? { ...dirty, before, after: new Uint8Array(0) } : null }
      if (dirty) {
        paint(mask, dirty)
        maskDirty.current = true
        setMaskEdited(true)
      }
      event.currentTarget.setPointerCapture(event.pointerId)
      return
    }
    if (tool === 'fill') {
      const before = snapshot({ x: 0, y: 0, w: image.width, h: image.height })
      const dirty = floodFill(mask, image.width, image.height, p.x, p.y, value)
      if (dirty) {
        pushUndo({ x: 0, y: 0, w: image.width, h: image.height, before, after: snapshot({ x: 0, y: 0, w: image.width, h: image.height }) })
        paint(mask, dirty)
        maskDirty.current = true
        setMaskEdited(true)
      }
      return
    }
    if (tool === 'picker') {
      const v = mask[Math.floor(p.y) * image.width + Math.floor(p.x)]
      setClassId(v)
      setStatus(`picked ${v === IGNORE_INDEX ? IGNORE_NAME : `${v}: ${project.classes[v] ?? '?'}`}`)
      return
    }
    if (tool === 'polygon') {
      // Closing: click near the first vertex (or >=3 points + Enter/double-click).
      if (polygon.length >= 3 && Math.hypot(p.x - polygon[0].x, p.y - polygon[0].y) < 10 / zoom) closePolygon()
      else setPolygon([...polygon, p])
    }
  }

  function closePolygon() {
    if (!image || !mask || polygon.length < 3) { setPolygon([]); return }
    const before = snapshot({ x: 0, y: 0, w: image.width, h: image.height })
    const dirty = fillPolygon(mask, image.width, image.height, polygon.map(p => [p.x, p.y]), classId)
    setPolygon([])
    if (dirty) {
      pushUndo({ ...dirty, before: crop(before, dirty), after: snapshot(dirty) })
      paint(mask, dirty)
      maskDirty.current = true
      setMaskEdited(true)
    }
  }
  function crop(full: Uint8Array, rect: { x: number; y: number; w: number; h: number }) {
    const out = new Uint8Array(rect.w * rect.h)
    for (let y = 0; y < rect.h; y++) out.set(full.subarray((rect.y + y) * image!.width + rect.x, (rect.y + y) * image!.width + rect.x + rect.w), y * rect.w)
    return out
  }

  function pointerMove(event: React.PointerEvent<HTMLDivElement>) {
    if (pan.current && viewport.current) {
      viewport.current.scrollTo(pan.current.left - event.clientX + pan.current.x, pan.current.top - event.clientY + pan.current.y)
      return
    }
    const p = coords(event)
    if (p) setHover(p)
    const s = stroke.current
    if (!s || !image || !mask || !p) return
    const value = tool === 'eraser' ? 0 : classId
    const dirty = strokeLine(mask, image.width, image.height, s.last.x, s.last.y, p.x, p.y, brush, value, preserve)
    s.last = p
    if (dirty) {
      paint(mask, dirty)
      maskDirty.current = true
      setMaskEdited(true)
      // Accumulate the stroke region so one undo restores the whole stroke.
      if (s.patch) {
        const x0 = Math.min(s.patch.x, dirty.x), y0 = Math.min(s.patch.y, dirty.y)
        const x1 = Math.max(s.patch.x + s.patch.w, dirty.x + dirty.w), y1 = Math.max(s.patch.y + s.patch.h, dirty.y + dirty.h)
        s.patch = { ...s.patch, x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
      }
    }
  }

  function pointerUp(event: React.PointerEvent<HTMLDivElement>) {
    if (stroke.current?.patch && mask && image) {
      const p = stroke.current.patch
      const merged = { x: p.x, y: p.y, w: p.w, h: p.h }
      stroke.current = null
      pushUndo({ ...merged, before: p.before.length === merged.w * merged.h ? p.before : expandBefore(p, merged), after: snapshot(merged) })
    } else stroke.current = null
    pan.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }
  function expandBefore(patch: Patch, rect: { x: number; y: number; w: number; h: number }) {
    // `before` covers the first stamped rect; outside it the current buffer is
    // unchanged by the stroke, so copy it from the live mask then overwrite the
    // known region with the stored before values.
    const out = snapshot(rect)
    for (let y = 0; y < patch.h; y++) {
      const dy = patch.y - rect.y + y
      if (dy < 0 || dy >= rect.h) continue
      out.set(patch.before.subarray(y * patch.w, (y + 1) * patch.w).subarray(0, Math.min(patch.w, rect.w - (patch.x - rect.x))), dy * rect.w + Math.max(0, patch.x - rect.x))
    }
    return out
  }

  // -- template apply -------------------------------------------------------- //

  async function applyTemplateRows(result: Record<string, { name: string; from: number | null }[]>) {
    const rows = result.classes
    const oldClasses = projectRef.current.classes
    const newClasses = rows.map(r => r.name)
    const deletedIds = oldClasses.map((_, i) => i).filter(i => !rows.some(r => r.from === i))
    const deletedTo: 0 | 255 = deletedIds.length ? deletedPixelsTo : 0
    const remap = templateRemap(oldClasses, rows, deletedTo)
    try {
      if (!isIdentityRemap(remap, oldClasses.length)) {
        if (maskNames.size) {
          if (!window.confirm(`${maskNames.size} stored mask(s) will be rewritten to the new class order. Continue?`)) return
          if (maskDirty.current) await saveMask(true)
          const response = await fetch(`/api/annotation/projects/${projectRef.current.id}/template`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ classes: newClasses, remap: [...remap] }),
          })
          const reply = await response.json()
          if (!response.ok) throw new Error(reply.error)
        }
        // The in-memory mask must follow even when nothing is stored yet.
        if (mask && image) {
          const remapped = remapLabels(mask, remap)
          setMask(remapped)
          redraw(remapped)
        }
        undoStack.current = []; redoStack.current = []; undoBytes.current = 0
      }
      const next = segProjectSchema.parse({ ...projectRef.current, classes: newClasses })
      commitProject(next)
      if (await saveProjectFor(next)) toast({ title: 'Template applied' })
      if (classId >= next.classes.length && classId !== IGNORE_INDEX) setClassId(1)
    } catch (error) { report(error) }
  }

  // -- imports / exports ------------------------------------------------------ //

  async function openUploadDialog() {
    if (!saved || dirtyProject) {
      if (!await saveAll()) return
    }
    const sanitize = (v: string) => v.replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '')
    setUploadFolder(setMeta?.imageFolder?.split('/')[0] || sanitize(project.name) || `set-${project.id.slice(0, 8)}`)
    setUploadOpen(true)
  }
  async function uploadImagesToServer() {
    const folderName = uploadFolder.trim()
    if (!/^[a-zA-Z0-9_-]+$/.test(folderName)) { report(new Error('Folder name can only contain letters, numbers, underscores and hyphens')); return }
    const files = project.images.filter(i => localFiles.current.has(i.name)).map(i => localFiles.current.get(i.name)!)
    if (!files.length) { report(new Error('No locally linked images to upload')); return }
    setUploadOpen(false)
    const result = await startBrowserUpload({ files, datasetName: folderName, format: 'annotation' })
    if (!result.started) { report(new Error(result.message || 'The upload could not be started')); return }
    const top = linkedTopFolder.current
    const imageFolder = top ? `${folderName}/${top}` : folderName
    try {
      const response = await fetch(`/api/annotation/projects/${project.id}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ imageFolder }),
      })
      const patch = await response.json()
      if (!response.ok) throw new Error(patch.error)
      setSetMeta(previous => ({ ...previous, imageFolder }))
      toast({ title: 'Image upload started', description: `Files upload to annotation/${folderName} in the background and are linked to this set.` })
    } catch (error) { report(error) }
  }

  /** Match uploaded masks to project images by basename stem (first match wins). */
  function matchByStem(files: File[]) {
    const byStem = new Map<string, string>()
    for (const image of projectRef.current.images) {
      const key = stem(image.name).toLowerCase()
      if (!byStem.has(key)) byStem.set(key, image.name)
    }
    const pairs: { file: File; name: string }[] = []
    const missing: string[] = []
    for (const file of files) {
      const name = byStem.get(stem(file.name).toLowerCase())
      if (name) pairs.push({ file, name })
      else missing.push(file.name)
    }
    return { pairs, missing }
  }

  async function postMaskImport(pairs: { file: File; name: string }[], overwrite: boolean, sourceClasses?: string[]) {
    const data = new FormData()
    for (const { file } of pairs) data.append('files', file, file.name)
    data.append('names', JSON.stringify(pairs.map(p => p.name)))
    data.append('overwrite', overwrite ? '1' : '0')
    if (sourceClasses) data.append('sourceClasses', JSON.stringify(sourceClasses))
    const response = await fetch(`/api/annotation/projects/${projectRef.current.id}/masks/import`, { method: 'POST', body: data })
    const result = await response.json()
    if (!response.ok) throw new Error(result.error || 'Mask import failed')
    const { imported, skipped, rejected } = result.data as { imported: string[]; skipped: string[]; rejected: string[] }
    setMaskNames(prev => new Set([...prev, ...pairs.map(p => p.name)]))
    // Reload the current mask if it was (re)imported.
    if (image && pairs.some(p => p.name === image.name)) await loadMask(image)
    // imported images are marked unreviewed/imported server-side; refresh the set.
    const updated = await (await fetch(`/api/annotation/projects?id=${projectRef.current.id}`)).json()
    if (updated.success) {
      const next = segProjectSchema.parse(updated.data)
      commitProject(next)
      commitSaved(next)
    }
    toast({ title: 'Mask import finished', description: `imported ${imported.length} / skipped ${skipped.length} / rejected ${rejected.length}${rejected.length ? ` — first rejection: ${rejected[0]}` : ''}` })
    if (rejected.length) setStatus(rejected.slice(0, 3).join('; '))
  }

  /** PaddleSeg dataset folder: class_names.txt + JPEGImages/ + Annotations/. */
  async function importDatasetFolder(files: File[]) {
    try {
      const list = new Map(files.map(f => [(f.webkitRelativePath || f.name).split('/').slice(1).join('/'), f]))
      const namesFile = [...list.entries()].find(([k]) => k === 'class_names.txt' || k.endsWith('/class_names.txt'))?.[1]
      if (!namesFile) throw new Error('No class_names.txt found in the picked folder')
      const classes = parseClassNamesTxt(await namesFile.text())
      // Merge the template by name: keep existing order, append unknown classes.
      const current = projectRef.current
      const noData = current.images.length === 0 && maskNames.size === 0
      const merged = noData ? classes : [...current.classes, ...classes.filter(c => !current.classes.includes(c))]
      if (merged.length > 255) throw new Error('The merged template exceeds 255 classes')
      commitProject(segProjectSchema.parse({ ...current, classes: merged }))
      const rel = (f: File) => f.webkitRelativePath || f.name
      const images = files.filter(f => rel(f).includes('JPEGImages/') && /\.(png|jpe?g|bmp|webp)$/i.test(f.name))
      const masks = files.filter(f => rel(f).includes('Annotations/') && /\.png$/i.test(f.name))
      const loaded = await loadFolder(images.length ? images : files.filter(f => /\.(png|jpe?g|bmp|webp)$/i.test(f.name) && !rel(f).includes('Annotations/')))
      if (masks.length) {
        if (!loaded || !await saveAll()) return
        const { pairs } = matchByStem(masks)
        await postMaskImport(pairs, maskNames.size ? window.confirm(`Some images already have masks. Overwrite them with the imported ones?`) : true, classes)
      }
    } catch (error) { report(error) }
  }

  async function importPredictionMasks(files: File[]) {
    try {
      if (!await saveAll()) return
      const { pairs, missing } = matchByStem(files)
      if (missing.length) setStatus(`${missing.length} file(s) matched no image stem (e.g. ${missing[0]})`)
      if (!pairs.length) throw new Error('No mask file matched an image name')
      await postMaskImport(pairs, importOverwrite)
    } catch (error) { report(error) }
  }

  // -- keyboard ------------------------------------------------------------ //

  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      if (event.target instanceof HTMLElement && event.target.closest('input, textarea, select, [contenteditable="true"], [role="dialog"]')) return
      if (busy || templateOpen || showHelp || statsOpen || uploadOpen) return
      const modifier = event.ctrlKey || event.metaKey
      if (modifier && event.key.toLowerCase() === 's') { event.preventDefault(); void saveAll(); return }
      if (modifier && event.key.toLowerCase() === 'z') { event.preventDefault(); if (event.shiftKey) redo(); else undo(); return }
      if (modifier && event.key.toLowerCase() === 'y') { event.preventDefault(); redo(); return }
      if (modifier && ['=', '+', '-', '0'].includes(event.key)) {
        event.preventDefault()
        if (event.key === '0') fit()
        else zoomBy(event.key === '-' ? 1 / 1.25 : 1.25)
        return
      }
      if (modifier && event.key === 'ArrowLeft') { event.preventDefault(); void navigate(index - 1); return }
      if (modifier && event.key === 'ArrowRight') { event.preventDefault(); void navigate(index + 1); return }
      if (event.key === ' ') { spaceDown.current = true; event.preventDefault(); return }
      if (event.key === 'ArrowLeft') { event.preventDefault(); void navigate(index - 1); return }
      if (event.key === 'ArrowRight') { event.preventDefault(); void navigate(index + 1); return }
      if (event.key === 'Escape') { setPolygon([]); return }
      if (event.key === 'Enter' && tool === 'polygon') { closePolygon(); return }
      if (event.key === 'Backspace' && tool === 'polygon') { setPolygon(p => p.slice(0, -1)); return }
      if (event.key === '[') { setBrush(b => Math.max(1, b - 2)); return }
      if (event.key === ']') { setBrush(b => Math.min(500, b + 2)); return }
      if (/^[0-9]$/.test(event.key)) {
        const v = Number(event.key)
        if (v < project.classes.length) setClassId(v)
        return
      }
      const keys: Record<string, Tool> = { b: 'brush', e: 'eraser', f: 'fill', i: 'picker', p: 'polygon' }
      if (keys[event.key.toLowerCase()]) { setTool(keys[event.key.toLowerCase()]); setPolygon([]); return }
      if (event.key.toLowerCase() === 'h') setShowMask(v => !v)
    }
    function keyup(event: KeyboardEvent) { if (event.key === ' ') spaceDown.current = false }
    window.addEventListener('keydown', keydown)
    window.addEventListener('keyup', keyup)
    return () => { window.removeEventListener('keydown', keydown); window.removeEventListener('keyup', keyup) }
  })

  // -- render --------------------------------------------------------------- //

  const hasMask = image ? maskNames.has(image.name) || maskEdited : false
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Segmentation annotation · pixel masks</h1>
          <p className="text-sm text-muted-foreground">{project.name} · {project.images.length} images · {maskNames.size} masks · {dirtyProject || maskEdited ? 'Unsaved changes' : 'Saved'}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" onClick={() => setShowHelp(true)}>Guide</Button>
          <Button disabled={busy || !project.images.length} onClick={() => void saveAll()}><Save className="mr-1 size-4" />{busy ? 'Working…' : 'Save Ctrl+S'}</Button>
          <Button variant="outline" onClick={() => setTemplateOpen(true)}>Template</Button>
          <Button variant="outline" disabled={!project.images.length} onClick={() => download('segmentation-project.json', segProjectSchema.parse(project))}><Download className="mr-1 size-4" />Export project</Button>
        </div>
      </div>
      <div className="grid gap-4 xl:grid-cols-[230px_minmax(0,1fr)_290px]" inert={busy}>
        <div className="space-y-3">
          <Card><CardHeader className="pb-2"><CardTitle className="text-sm">Set & images</CardTitle></CardHeader><CardContent className="space-y-3">
            <Input aria-label="Set name" value={project.name} onChange={e => setProject({ ...project, name: e.target.value })} />
            <label className="block cursor-pointer rounded border border-dashed p-3 text-center text-sm">
              Link image folder
              <input type="file" className="hidden" multiple {...{ webkitdirectory: '', directory: '' }}
                disabled={busy} onChange={e => { void loadFolder(Array.from(e.target.files ?? [])); e.target.value = '' }} />
            </label>
            <label className="block cursor-pointer rounded border border-dashed p-3 text-center text-sm">
              Pick images
              <input type="file" className="hidden" multiple accept="image/*"
                disabled={busy} onChange={e => { void loadFolder(Array.from(e.target.files ?? [])); e.target.value = '' }} />
            </label>
            <Button className="w-full" variant="outline" disabled={busy || !project.images.some(i => localFiles.current.has(i.name))} onClick={() => void openUploadDialog()}>
              <UploadCloud className="mr-1 size-4" />Upload images to server
            </Button>
            {setMeta?.imageFolder && <Button className="w-full" variant="outline" onClick={() => void loadServerAssets(project)}>Reload linked server folder</Button>}
            <label className="block cursor-pointer rounded border border-dashed p-3 text-center text-sm">
              Import PaddleSeg dataset folder
              <input type="file" className="hidden" multiple {...{ webkitdirectory: '', directory: '' }}
                disabled={busy} onChange={e => { void importDatasetFolder(Array.from(e.target.files ?? [])); e.target.value = '' }} />
            </label>
            <div className="space-y-1">
              <label className="block cursor-pointer rounded border border-dashed p-3 text-center text-sm">
                Import masks (model predictions)
                <input type="file" className="hidden" multiple accept="image/*,.png"
                  disabled={busy} onChange={e => { void importPredictionMasks(Array.from(e.target.files ?? [])); e.target.value = '' }} />
              </label>
              <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={importOverwrite} onChange={e => setImportOverwrite(e.target.checked)} />Overwrite existing masks</label>
              <p className="text-xs text-amber-600">Use PaddleSeg's <code>pseudo_color_prediction/</code> output (palette index = class id), never <code>added_prediction/</code>.</p>
            </div>
            <label className="block cursor-pointer text-sm underline">Import project JSON
              <input type="file" accept=".json" className="hidden" disabled={busy} onChange={async e => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (!file) return
                try {
                  const raw = JSON.parse((await file.text()).replace(/^﻿/, ''))
                  if (raw?.format === 'autotrain-segmentation' && (raw.id === project.id || !project.images.length)) {
                    loadProject(raw)
                  } else if (raw?.format === 'autotrain-segmentation') {
                    // Merge the imported template into the current one by name.
                    const incoming = segProjectSchema.parse(raw)
                    const current = projectRef.current
                    const merged = [...current.classes, ...incoming.classes.filter(c => !current.classes.includes(c))]
                    if (merged.length > 255) throw new Error('The merged template exceeds 255 classes')
                    commitProject(segProjectSchema.parse({ ...current, classes: merged }))
                    toast({ title: 'Template merged', description: 'Class names were merged by name; images stay with this set.' })
                  } else throw new Error('Not a segmentation project JSON')
                } catch (error) { report(error) }
              }} />
            </label>
            <Button className="w-full" variant="outline" onClick={() => loadProject(newSegProject())}>New segmentation set</Button>
            <p className="text-xs text-muted-foreground">Masks are stored on the server next to the set. Class 0 is the background; 255 is __ignore__.</p>
          </CardContent></Card>
          <div className="max-h-[420px] space-y-1 overflow-auto rounded border p-1" aria-label="Image list">
            {project.images.map((item, i) => <button key={item.name} className={`block w-full rounded p-2 text-left text-xs ${i === index ? 'bg-accent' : 'hover:bg-muted'}`} onClick={() => void navigate(i)}>
              <span className="break-all">{item.reviewed ? '✓ ' : '○ '}{item.name}</span>
              <span className="block text-muted-foreground">
                {maskNames.has(item.name) ? '● mask' : 'no mask'}{item.source === 'imported' ? ' · imported' : ''} · {splitNames[item.split]}{!assets[item.name] && ' · image missing'}
              </span>
            </button>)}
          </div>
        </div>
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center gap-2 rounded border p-2">
            {([
              ['brush', 'Brush (B)', Brush], ['eraser', 'Eraser (E)', Eraser], ['fill', 'Fill (F)', PaintBucket],
              ['picker', 'Picker (I)', Pipette], ['polygon', 'Polygon (P)', Hexagon],
            ] as const).map(([value, text, Icon]) => <Button key={value} size="sm" variant={tool === value ? 'default' : 'outline'} onClick={() => { setTool(value); setPolygon([]) }}>
              <Icon className="mr-1 size-4" />{text}
            </Button>)}
            <Button size="icon" variant="outline" aria-label="Undo" onClick={undo}><Undo2 className="size-4" /></Button>
            <Button size="icon" variant="outline" aria-label="Redo" onClick={redo}><Redo2 className="size-4" /></Button>
            <Button size="icon" variant="outline" aria-label="Zoom in" onClick={() => zoomBy(1.25)}><ZoomIn className="size-4" /></Button>
            <Button size="icon" variant="outline" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.25)}><ZoomOut className="size-4" /></Button>
            <Button variant="outline" size="sm" onClick={() => fit()}>Fit {Math.round(zoom * 100)}%</Button>
            <Button variant="outline" size="sm" onClick={() => commitZoom(1)}>100%</Button>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs">
            <label className="flex items-center gap-2">Brush [{brush}]<input type="range" min={1} max={500} value={brush} onChange={e => setBrush(Number(e.target.value))} /></label>
            <label className="flex items-center gap-2">Opacity<input type="range" min={0} max={1} step={0.05} value={opacity} onChange={e => setOpacity(Number(e.target.value))} /></label>
            <label className="flex items-center gap-1"><input type="checkbox" checked={preserve} onChange={e => setPreserve(e.target.checked)} />Paint over background only</label>
            <label className="flex items-center gap-1"><input type="checkbox" checked={outline} onChange={e => setOutline(e.target.checked)} />Outline only</label>
            <label className="flex items-center gap-1"><input type="checkbox" checked={showMask} onChange={e => setShowMask(e.target.checked)} />Show mask (H)</label>
            <label className="flex items-center gap-1"><input type="checkbox" checked={keepZoom} onChange={e => setKeepZoom(e.target.checked)} />Keep zoom when switching</label>
          </div>
          <div ref={viewport} className="relative h-[600px] overflow-auto rounded border bg-slate-950"
            onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
            onPointerCancel={() => { stroke.current = null; pan.current = null }}
            onDoubleClick={() => tool === 'polygon' && closePolygon()}
            onContextMenu={e => e.preventDefault()}>
            {image && asset ? <div className="relative" style={{ width: image.width * zoom, height: image.height * zoom }}>
              {/* Local blob/server URL with dynamic dimensions — next/image can't wrap it. */}
              <img src={asset.url} alt={image.name} draggable={false} className="absolute left-0 top-0 select-none" style={{ width: image.width * zoom, height: image.height * zoom, imageRendering: zoom > 1.5 ? 'pixelated' : undefined }} />
              <canvas ref={overlay} width={image.width} height={image.height}
                className="absolute left-0 top-0"
                style={{ width: image.width * zoom, height: image.height * zoom, imageRendering: 'pixelated', opacity: showMask ? opacity : 0, cursor: 'crosshair' }} />
              {polygon.length > 0 && <svg className="pointer-events-none absolute left-0 top-0" width={image.width * zoom} height={image.height * zoom} viewBox={`0 0 ${image.width} ${image.height}`} style={{ overflow: 'visible' }}>
                <polyline points={[...polygon, ...(hover ? [hover] : [])].map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="#38bdf8" strokeWidth={2 / zoom} strokeDasharray={`${5 / zoom} ${4 / zoom}`} />
                {polygon.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={3 / zoom} fill="#38bdf8" />)}
              </svg>}
              {(tool === 'brush' || tool === 'eraser') && hover && <div className="pointer-events-none absolute rounded-full border border-white/70" style={{
                width: brush * 2 * zoom, height: brush * 2 * zoom,
                left: hover.x * zoom - brush * zoom, top: hover.y * zoom - brush * zoom,
              }} />}
            </div> : <div className="flex h-full items-center justify-center p-8 text-center text-sm text-slate-300">{image ? 'Set loaded; link the image folder or pick images.' : 'Load images to start. Class 0 is background, 255 is ignore.'}</div>}
          </div>
          <div className="flex items-center justify-between gap-2">
            <Button variant="outline" disabled={index <= 0} onClick={() => void navigate(index - 1)}>Prev ←</Button>
            <span className="truncate text-xs">{image ? `${index + 1}/${project.images.length} · ${image.name} · ${image.width}×${image.height} · ${status}` : 'Not loaded'}</span>
            <Button variant="outline" disabled={index >= project.images.length - 1} onClick={() => void navigate(index + 1)}>Next →</Button>
          </div>
          {image && <Card><CardContent className="space-y-3 pt-4">
            <div className="grid gap-3 sm:grid-cols-3">
              <label className="space-y-1 text-xs">Capture batch
                <Input value={image.group} onChange={e => setProject({ ...project, images: project.images.map((v, i) => i === index ? { ...v, group: e.target.value } : v) })} placeholder="e.g. lot_01_camera_A" />
              </label>
              <label className="space-y-1 text-xs">Split
                <select className={selectClass} value={image.split} onChange={e => setProject({ ...project, images: project.images.map((v, i) => i === index ? { ...v, split: e.target.value as SegImage['split'] } : v) })}>
                  {Object.entries(splitNames).map(([value, text]) => <option key={value} value={value}>{text}</option>)}
                </select>
              </label>
              <Button className="self-end" variant="outline" disabled={!image.group} onClick={() => {
                setProject({ ...project, images: project.images.map(v => v.group === image.group ? { ...v, split: image.split } : v) })
              }}>Apply split to the same batch</Button>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <Button variant={image.reviewed ? 'secondary' : 'default'} onClick={() => setProject({ ...project, images: project.images.map((v, i) => i === index ? { ...v, reviewed: !v.reviewed } : v) })}>
                {image.reviewed ? '✓ Reviewed (click to unmark)' : 'Mark image reviewed'}
              </Button>
              <Button variant="outline" disabled={!hasMask} onClick={async () => {
                if (!window.confirm('Delete the stored mask for this image?')) return
                const response = await fetch(`/api/annotation/projects/${project.id}/masks?name=${encodeURIComponent(image.name)}`, { method: 'DELETE' })
                if (response.ok) {
                  setMaskNames(prev => { const n = new Set(prev); n.delete(image.name); return n })
                  const fresh = new Uint8Array(image.width * image.height)
                  setMask(fresh); maskDirty.current = false; setMaskEdited(false); redraw(fresh)
                } else report(new Error('Could not delete the mask'))
              }}><Trash2 className="mr-1 size-4" />Clear mask</Button>
              <Button variant="outline" disabled={!mask} onClick={() => setStatsOpen(true)}>Pixel stats</Button>
            </div>
          </CardContent></Card>}
        </div>
        <div className="space-y-3">
          <Card><CardHeader className="pb-2"><CardTitle className="text-sm">Classes</CardTitle></CardHeader><CardContent className="space-y-1">
            {project.classes.map((name, i) => <button key={`${name}-${i}`} className={`flex w-full items-center gap-2 rounded p-1.5 text-left text-xs ${classId === i ? 'bg-accent font-medium' : 'hover:bg-muted'}`} onClick={() => setClassId(i)}>
              <span className="size-3.5 shrink-0 rounded-sm border" style={{ background: i === 0 ? 'transparent' : `rgb(${palette[i].join(',')})` }} />
              {i}: {name}
            </button>)}
            <button className={`flex w-full items-center gap-2 rounded p-1.5 text-left text-xs ${classId === IGNORE_INDEX ? 'bg-accent font-medium' : 'hover:bg-muted'}`} onClick={() => setClassId(IGNORE_INDEX)}>
              <span className="size-3.5 shrink-0 rounded-sm border bg-white" />255: {IGNORE_NAME}
            </button>
          </CardContent></Card>
        </div>
      </div>
      <TemplateEditor open={templateOpen} onOpenChange={setTemplateOpen} onApply={r => void applyTemplateRows(r)} exportName="segmentation-template"
        description="Class order defines the pixel values in the masks (0 is the background and cannot change). Reordering or deleting classes rewrites stored masks."
        sections={[{ key: 'classes', title: 'Classes', items: project.classes, fixedFirst: true, min: 2,
          usage: name => { const i = project.classes.indexOf(name); return i > 0 && mask && labelStats(mask).get(i) ? 'has pixels in this mask' : '' } }]}
        footer={<label className="flex items-center gap-2 text-xs">
          Pixels of deleted classes
          <select className="rounded-md border bg-background px-2 py-1 text-xs" value={deletedPixelsTo} onChange={e => setDeletedPixelsTo(Number(e.target.value) as 0 | 255)}>
            <option value={0}>Clear to background (0)</option>
            <option value={IGNORE_INDEX}>Mark as ignore (255)</option>
          </select>
        </label>} />
      <Dialog open={statsOpen} onOpenChange={setStatsOpen}><DialogContent className="sm:max-w-md"><DialogHeader><DialogTitle>Pixel stats — {image?.name}</DialogTitle></DialogHeader>
        <div className="text-sm">{mask && image ? [...labelStats(mask).entries()].sort((a, b) => a[0] - b[0]).map(([v, count]) =>
          <p key={v}>{v === IGNORE_INDEX ? IGNORE_NAME : `${v}: ${project.classes[v] ?? '?'}`} — {(100 * count / mask.length).toFixed(1)}%</p>) : <p>No mask.</p>}</div>
      </DialogContent></Dialog>
      <Dialog open={uploadOpen} onOpenChange={setUploadOpen}><DialogContent className="sm:max-w-md"><DialogHeader><DialogTitle>Upload images to server</DialogTitle><DialogDescription>The locally linked images are uploaded in the background to annotation/&lt;folder&gt; under your storage directory and linked to this set.</DialogDescription></DialogHeader>
        <div className="space-y-3">
          <label className="block text-sm">Server folder name<Input className="mt-1" value={uploadFolder} onChange={e => setUploadFolder(e.target.value)} /></label>
          <Button disabled={busy || !/^[a-zA-Z0-9_-]+$/.test(uploadFolder.trim())} onClick={() => void uploadImagesToServer()}>Start upload</Button>
        </div>
      </DialogContent></Dialog>
      <Dialog open={showHelp} onOpenChange={setShowHelp}><DialogContent className="sm:max-w-2xl"><DialogHeader><DialogTitle>Segmentation annotation guide</DialogTitle><DialogDescription>Paint one label per pixel; adjacent regions share their boundary by construction.</DialogDescription></DialogHeader>
        <ol className="list-decimal space-y-2 pl-5 text-sm">
          <li>Set the class template first (class 0 is always _background_; 255 is __ignore__ and is never trained on).</li>
          <li>Paint with the brush, fill enclosed regions, or close a polygon. The eraser paints background. Switching images saves the current mask automatically.</li>
          <li>Review each image (masks from model predictions count as unreviewed until checked) and assign splits or capture batches.</li>
          <li>Save, then use "Import segmentation annotations" in Datasets to build a PaddleSeg dataset — the output layout matches <code>tools/napari_seg/annotate.py</code>, so <code>annotate.py --out &lt;data dir&gt;</code> can resume it.</li>
        </ol>
        <p className="text-sm">Shortcuts: B brush · E eraser · F fill · I picker · P polygon · [ ] brush size · 0–9 class id · H toggle mask · Space/Alt/middle-drag pan · Ctrl+wheel zoom · Ctrl+0 fit · ←/→ or Ctrl+←/→ prev/next (auto-saves) · Ctrl+Z/Y undo/redo · Ctrl+S save.</p>
      </DialogContent></Dialog>
    </div>
  )
}
