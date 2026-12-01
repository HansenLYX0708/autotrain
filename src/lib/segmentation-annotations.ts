/**
 * Browser/server shared contract for pixel-mask (PaddleSeg-style) annotation.
 *
 * A mask is a 2-D uint8 label map: the pixel value IS the class id,
 * 0 is always `_background_` and 255 is always `__ignore__`. The set's
 * `classes` array indexes directly into it — reordering classes therefore
 * renumbers every stored mask (see `templateRemap` and the
 * `/api/annotation/projects/[id]/template` route).
 *
 * Mirrors tools/napari_seg/annotate.py so a dataset exported here can be
 * resumed by `annotate.py --out <data dir>` and vice versa.
 */
import { z } from 'zod'
import { uuid } from './browser-safe'
import { getSegColorMap, type RGB } from './seg-colors'

export const BACKGROUND = '_background_'
export const IGNORE_INDEX = 255
export const IGNORE_NAME = '__ignore__'

const className = z.string().trim().min(1).max(100).refine(v => !/[\r\n]/.test(v), 'Class name must be one line')
const relativePath = z.string().min(1).max(500).refine(
  v => !/[\\:\x00-\x1f]/.test(v) && v.split('/').every(s => s && s !== '.' && s !== '..'),
  'Image name must be a relative path with forward slashes',
)
export const segImageSchema = z.object({
  name: relativePath,
  width: z.number().int().positive(), height: z.number().int().positive(),
  reviewed: z.boolean(),
  split: z.enum(['unassigned', 'train', 'val', 'test']),
  group: z.string().trim().max(200),
  /** 'imported' = mask came from an external file (e.g. model predictions). */
  source: z.enum(['manual', 'imported']).optional(),
})
export const segProjectSchema = z.object({
  format: z.literal('autotrain-segmentation'),
  version: z.literal(1),
  id: z.string().uuid(),
  name: className,
  classes: z.array(className).min(2).max(255).refine(v => new Set(v).size === v.length, 'Class names must be unique'),
  images: z.array(segImageSchema).max(50000),
}).superRefine((project, ctx) => {
  if (project.classes[0] !== BACKGROUND) ctx.addIssue({ code: 'custom', path: ['classes', 0], message: `First class must be ${BACKGROUND}` })
  const seen = new Set<string>()
  project.images.forEach((image, i) => {
    const key = image.name.toLowerCase()
    if (seen.has(key)) ctx.addIssue({ code: 'custom', path: ['images', i], message: `Duplicate image: ${image.name}` })
    seen.add(key)
  })
})

export type SegImage = z.infer<typeof segImageSchema>
export type SegProject = z.infer<typeof segProjectSchema>
export type SegSplit = SegImage['split']

export function newSegProject(): SegProject {
  return {
    format: 'autotrain-segmentation', version: 1, id: uuid(),
    name: 'segmentation', classes: [BACKGROUND, 'class_1'], images: [],
  }
}

/** Full 256-entry RGB palette: VOC colors for the classes, white for ignore. */
export function segPalette(numClasses: number): RGB[] {
  const palette: RGB[] = Array.from({ length: 256 }, () => [0, 0, 0] as RGB)
  getSegColorMap(numClasses).forEach((color, i) => { palette[i] = color })
  palette[IGNORE_INDEX] = [255, 255, 255]
  return palette
}

/**
 * Make a filename safe for PaddleSeg's whitespace-separated list files:
 * basename only, anything outside ASCII [A-Za-z0-9._-] becomes '_', runs
 * collapse, edges trimmed. Mirror of annotate.py `sanitize()`.
 */
export function sanitizeSegName(name: string): string {
  const base = name.split('/').pop()!
  const dot = base.lastIndexOf('.')
  const stem = dot > 0 ? base.slice(0, dot) : base
  const ext = dot > 0 ? base.slice(dot) : ''
  const clean = stem.replace(/[^\w.-]+/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '')
  return `${clean || 'image'}${ext}`
}

/**
 * Map every image name to its unique (image, mask) dataset names; collisions
 * after sanitizing get `_2`, `_3`, ... suffixes. Mirror of annotate.py
 * `build_name_map` (sorted input order decides who keeps the plain name).
 */
export function buildSegNameMap(names: string[]): Map<string, { image: string; mask: string }> {
  const used = new Set<string>()
  const map = new Map<string, { image: string; mask: string }>()
  for (const name of [...names].sort()) {
    const safe = sanitizeSegName(name)
    const dot = safe.lastIndexOf('.')
    const base = dot > 0 ? safe.slice(0, dot) : safe
    const ext = dot > 0 ? safe.slice(dot) : ''
    let stem = base, n = 2
    while (used.has(stem)) stem = `${base}_${n++}`
    used.add(stem)
    map.set(name, { image: `${stem}${ext}`, mask: `${stem}.png` })
  }
  return map
}

/** Rewrite every pixel through `remap` (old value -> new value). */
export function remapLabels(buf: Uint8Array, remap: Uint8Array): Uint8Array {
  const out = new Uint8Array(buf.length)
  for (let i = 0; i < buf.length; i++) out[i] = remap[buf[i]]
  return out
}

/** 4-connected flood fill: recolors the contiguous region of the clicked value. */
export function floodFill(buf: Uint8Array, w: number, h: number, x: number, y: number, value: number) {
  x = Math.floor(x); y = Math.floor(y)
  if (x < 0 || y < 0 || x >= w || y >= h) return null
  const target = buf[y * w + x]
  if (target === value) return null
  const stack = [y * w + x]
  buf[y * w + x] = value
  let minX = x, maxX = x, minY = y, maxY = y
  while (stack.length) {
    const i = stack.pop()!
    const px = i % w, py = (i / w) | 0
    if (px < minX) minX = px; if (px > maxX) maxX = px
    if (py < minY) minY = py; if (py > maxY) maxY = py
    if (px > 0 && buf[i - 1] === target) { buf[i - 1] = value; stack.push(i - 1) }
    if (px < w - 1 && buf[i + 1] === target) { buf[i + 1] = value; stack.push(i + 1) }
    if (py > 0 && buf[i - w] === target) { buf[i - w] = value; stack.push(i - w) }
    if (py < h - 1 && buf[i + w] === target) { buf[i + w] = value; stack.push(i + w) }
  }
  return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 }
}

export type DirtyRect = { x: number; y: number; w: number; h: number }

/** Stamp a filled circle of `value`; `preserve` paints over background (0) only. */
export function stampCircle(
  buf: Uint8Array, w: number, h: number,
  cx: number, cy: number, r: number, value: number, preserve = false,
): DirtyRect | null {
  const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(w - 1, Math.ceil(cx + r))
  const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(h - 1, Math.ceil(cy + r))
  if (x0 > x1 || y0 > y1) return null
  const r2 = r * r
  let dirty = false
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx
      if (dx * dx + dy * dy > r2) continue
      const i = y * w + x
      if (preserve && buf[i] !== 0) continue
      if (buf[i] !== value) { buf[i] = value; dirty = true }
    }
  }
  return dirty ? { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 } : null
}

/** Stamp circles along the segment (x0,y0)->(x1,y1); returns the union dirty rect. */
export function strokeLine(
  buf: Uint8Array, w: number, h: number,
  x0: number, y0: number, x1: number, y1: number,
  r: number, value: number, preserve = false,
): DirtyRect | null {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / Math.max(1, r / 2)))
  let union: DirtyRect | null = null
  for (let i = 0; i <= steps; i++) {
    const t = i / steps
    const dirty = stampCircle(buf, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, value, preserve)
    if (dirty) union = union ? {
      x: Math.min(union.x, dirty.x), y: Math.min(union.y, dirty.y),
      w: Math.max(union.x + union.w, dirty.x + dirty.w) - Math.min(union.x, dirty.x),
      h: Math.max(union.y + union.h, dirty.y + dirty.h) - Math.min(union.y, dirty.y),
    } : dirty
  }
  return union
}

/**
 * Even-odd scanline polygon fill. Writes `value` into `buf` for every pixel
 * whose center (x+0.5, y+0.5) lies inside the polygon. (Shared with the
 * labelme-to-paddleseg conversion route.)
 */
export function fillPolygon(
  buf: Uint8Array, width: number, height: number,
  points: number[][], value: number,
): DirtyRect | null {
  const n = points.length
  if (n < 3) return null
  let yMin = Infinity, yMax = -Infinity
  for (const p of points) { if (p[1] < yMin) yMin = p[1]; if (p[1] > yMax) yMax = p[1] }
  const yStart = Math.max(0, Math.floor(yMin))
  const yEnd = Math.min(height - 1, Math.ceil(yMax))
  let minX = width, maxX = -1, minY = height, maxY = -1
  for (let y = yStart; y <= yEnd; y++) {
    const scanY = y + 0.5
    const xs: number[] = []
    for (let i = 0; i < n; i++) {
      const x1 = points[i][0], y1 = points[i][1]
      const x2 = points[(i + 1) % n][0], y2 = points[(i + 1) % n][1]
      // Half-open interval avoids double-counting vertices and horizontal edges.
      if ((y1 <= scanY && scanY < y2) || (y2 <= scanY && scanY < y1)) {
        xs.push(x1 + (scanY - y1) / (y2 - y1) * (x2 - x1))
      }
    }
    if (xs.length < 2) continue
    xs.sort((a, b) => a - b)
    const rowOffset = y * width
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xStart = Math.max(0, Math.ceil(xs[k] - 0.5))
      const xEnd = Math.min(width - 1, Math.floor(xs[k + 1] - 0.5))
      for (let x = xStart; x <= xEnd; x++) buf[rowOffset + x] = value
      if (xStart <= xEnd) {
        if (xStart < minX) minX = xStart; if (xEnd > maxX) maxX = xEnd
        if (y < minY) minY = y; if (y > maxY) maxY = y
      }
    }
  }
  return maxX >= 0 ? { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 } : null
}

/** Pixel counts per label value present in the buffer. */
export function labelStats(buf: Uint8Array): Map<number, number> {
  const counts = new Map<number, number>()
  for (let i = 0; i < buf.length; i++) counts.set(buf[i], (counts.get(buf[i]) ?? 0) + 1)
  return counts
}

/**
 * Old id -> new id lookup for a template edit. `newRows[i].from` is the row's
 * previous class index (null = newly added). Old ids absent from `from` were
 * deleted and collapse to `deletedTo` (0 background or 255 ignore); the
 * ignore id always maps to itself.
 */
export function templateRemap(
  oldClasses: string[], newRows: { name: string; from: number | null }[], deletedTo: 0 | 255 = 0,
): Uint8Array {
  const remap = new Uint8Array(256)
  const kept = new Map<number, number>()
  newRows.forEach((row, id) => { if (row.from !== null) kept.set(row.from, id) })
  for (let id = 0; id < 256; id++) remap[id] = id === IGNORE_INDEX ? IGNORE_INDEX : (kept.get(id) ?? deletedTo)
  // `from` values beyond oldClasses are tolerated but map nothing real.
  for (const [from, to] of kept) if (from >= oldClasses.length) remap[from] = to
  return remap
}

/** True when every real class id (and the ignore id) maps to itself. */
export function isIdentityRemap(remap: Uint8Array, numClasses: number): boolean {
  for (let i = 0; i < numClasses; i++) if (remap[i] !== i) return false
  return remap[IGNORE_INDEX] === IGNORE_INDEX
}

/**
 * Parse a PaddleSeg `class_names.txt`: trim, drop blanks, prepend
 * `_background_` when missing, reject duplicates, at most 255 names.
 * Mirror of annotate.py `resolve_class_names`.
 */
export function parseClassNamesTxt(text: string): string[] {
  const names = text.split(/\r?\n/).map(v => v.trim()).filter(Boolean)
  if (names[0] !== BACKGROUND) names.unshift(BACKGROUND)
  if (new Set(names).size !== names.length) throw new Error(`Duplicate class names: ${names.join(', ')}`)
  if (names.length > 255) throw new Error('At most 255 classes are supported (255 is the ignore index)')
  return names
}
