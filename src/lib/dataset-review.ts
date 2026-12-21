import { z } from 'zod'
import type { CocoAnnotationEntry, CocoDocEntry, CocoImageEntry } from './dataset-analysis'

const rect = z.tuple([z.number(), z.number(), z.number(), z.number()])
const edit = z.object({ index: z.int().nonnegative().nullable(), category: z.int(), bbox: rect.nullable() })
export const reviewPatch = z.object({
  version: z.string(), imageId: z.int(),
  changes: z.array(edit), removed: z.array(z.int().nonnegative()),
}).refine(p => p.changes.length + p.removed.length > 0)
export type ReviewBox = z.infer<typeof edit> & { locked: boolean }
export type ReviewImage = CocoImageEntry & { path: string; boxes: ReviewBox[] }
export const reviewPageSize = 24

export function reviewBox(a: CocoAnnotationEntry, index: number): ReviewBox {
  const locked = !!a.segmentation && (!Array.isArray(a.segmentation) || a.segmentation.length > 0)
  return { index, category: a.category_id, bbox: rect.safeParse(a.bbox).data ?? null, locked }
}

export function applyReview(doc: CocoDocEntry, patch: z.infer<typeof reviewPatch>) {
  const images = doc.images.filter(i => i.id === patch.imageId)
  if (images.length !== 1) throw new Error('Missing or ambiguous image ID.')
  const [image] = images
  const categories = new Set(doc.categories.map(c => c.id))
  const seen = new Set<number>()
  function original(index: number) {
    const a = doc.annotations[index]
    if (!a || a.image_id !== image.id || seen.has(index)) throw new Error('Invalid annotation selection.')
    seen.add(index)
    return a
  }
  const removed = new Set(patch.removed)
  patch.removed.forEach(original)
  let maxId = doc.annotations.reduce((max, a) => Math.max(max, Number(a.id) || 0), 0)
  const additions: CocoAnnotationEntry[] = []
  for (const { index, category, bbox } of patch.changes) {
    if (!categories.has(category)) throw new Error('Select a valid class.')
    const a = index === null ? null : original(index)
    const before = a && reviewBox(a, index!)
    if (before && JSON.stringify(before.bbox) === JSON.stringify(bbox)) {
      a!.category_id = category
      continue
    }
    if (before?.locked) throw new Error('Cannot reshape a box linked to a segmentation mask.')
    if (!bbox) throw new Error('Missing bounding box.')
    const [x, y, w, h] = bbox
    if (x < 0 || y < 0 || w <= 0 || h <= 0 || !(x + w <= (image.width ?? 0) + 1e-6 && y + h <= (image.height ?? 0) + 1e-6)) {
      throw new Error('Boxes must have positive size and fit inside the image.')
    }
    const values = { category_id: category, bbox, area: w * h }
    if (a) Object.assign(a, values)
    else {
      if (!Number.isSafeInteger(++maxId)) throw new Error('Cannot allocate an annotation ID.')
      additions.push({ id: maxId, image_id: image.id, iscrowd: 0, ...values })
    }
  }
  doc.annotations = doc.annotations.filter((_, i) => !removed.has(i)).concat(additions)
}
