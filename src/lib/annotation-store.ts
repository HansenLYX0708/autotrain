/**
 * Server-only storage for localization annotation projects.
 *
 * Projects are JSON files at `annotations/<toSafeSlug(userId)>/projects/<uuid>.json`
 * (the schema lives in `localization-annotations.ts` and is shared with the
 * Python data-prep tool — do NOT add fields to it). Lifecycle metadata that the
 * project format cannot carry lives in a sidecar `<uuid>.meta.json` next to it.
 *
 * Lifecycle rule: an annotation set is `active` while it is being worked on and
 * auto-archives 7 days after its last save (ARCHIVE_AFTER_DAYS, counted from
 * `activeSince`). Every save re-activates it; archiving never deletes anything.
 * Sets without a sidecar (everything saved before this feature) derive
 * activeSince/createdAt from the project file's mtime/birthtime, so legacy sets
 * older than 7 days auto-archive on the first listing — that is intended.
 *
 * Segmentation sets (format 'autotrain-segmentation') share this directory so
 * list/archive/rename/delete/upload-images work identically; their pixel masks
 * live in `<uuid>.masks/<sha1(image.name).hex>.png` as 8-bit paletted PNGs.
 * Readers must dispatch on the `format` field via `parseAnyProject`.
 */
import fs from 'fs/promises'
import path from 'path'
import { randomUUID } from 'crypto'
import { createHash } from 'crypto'
import { projectSchema, type AnnotationProject } from './localization-annotations'
import { segPalette, segProjectSchema, type SegProject } from './segmentation-annotations'
import { encodePalettedPng } from './paletted-png'
import { isInside, toSafeSlug } from './safe-path'

export const ARCHIVE_AFTER_DAYS = 7

export type AnyAnnotationProject = AnnotationProject | SegProject
export type AnnotationKind = 'localization' | 'segmentation'

/** Parse a stored project JSON, dispatching on its `format` field. */
export function parseAnyProject(raw: unknown): AnyAnnotationProject {
  const format = (raw as { format?: string } | null)?.format
  if (format === 'autotrain-localization') return projectSchema.parse(raw)
  if (format === 'autotrain-segmentation') return segProjectSchema.parse(raw)
  throw new Error(`Unknown annotation project format: ${String(format)}`)
}

export type AnnotationSetStatus = 'active' | 'archived'
export type ArchivedReason = 'auto' | 'manual'

export interface AnnotationSetMeta {
  status: AnnotationSetStatus
  /** ISO timestamp of the last activation (save counts as an activation). */
  activeSince: string
  archivedAt?: string
  archivedReason?: ArchivedReason
  createdAt: string
  /**
   * Server image root for the set's pictures, relative to the owner's
   * `annotation/` upload dir (`"<uploadFolder>/<pickedTopFolder>"`, forward
   * slashes). Set by the "Upload images to server" flow; resolved to an
   * absolute `imagesRoot` at read time.
   */
  imageFolder?: string
}

export interface AnnotationSetSummary extends AnnotationSetMeta {
  id: string
  name: string
  kind: AnnotationKind
  images: number
  reviewedImages: number
  instances: number
  labels: number
  /** activeSince + ARCHIVE_AFTER_DAYS, present only while status is active. */
  archiveAt?: string
  /** Project file mtime — "last saved". */
  modified: string
  /** Relative server image folder (from the meta sidecar), if linked. */
  imageFolder?: string
  /** Absolute server image root (resolved against the owner's storage), if linked. */
  imagesRoot?: string
}

/**
 * Resolve a set's relative `imageFolder` to an absolute path inside the
 * owner's `annotation/` storage. Returns undefined when unset or unsafe.
 */
export function resolveAnnotationImagesRoot(
  userDatabasePath: string | null | undefined,
  username: string,
  imageFolder?: string,
): string | undefined {
  if (!userDatabasePath || !imageFolder) return undefined
  const userRoot = path.join(userDatabasePath, username)
  const root = path.resolve(userRoot, 'annotation', imageFolder)
  return isInside(userRoot, root) ? root : undefined
}

export const projectsDir = (userId: string) =>
  path.join(process.cwd(), 'annotations', toSafeSlug(userId, 'user'), 'projects')

export const validId = (id: string) =>
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id)

export const projectPath = (dir: string, id: string) => path.join(dir, `${id}.json`)
const metaPath = (dir: string, id: string) => path.join(dir, `${id}.meta.json`)
const masksDir = (dir: string, id: string) => path.join(dir, `${id}.masks`)

/**
 * Mask file for one image: `<uuid>.masks/<sha1(image.name).hex>.png`.
 * Hashing the relative-path image name keeps mask files flat, unambiguous
 * and immune to characters the filesystem cannot store.
 */
export function maskPath(dir: string, id: string, imageName: string) {
  const file = path.join(masksDir(dir, id), `${createHash('sha1').update(imageName).digest('hex')}.png`)
  if (!isInside(dir, file)) throw new Error('Invalid mask path')
  return file
}

/** Atomically replace a stored mask (crash mid-write cannot leave half a PNG). */
export async function writeMaskAtomic(file: string, width: number, height: number, labels: Uint8Array, numClasses: number) {
  const png = encodePalettedPng(width, height, labels, segPalette(numClasses))
  const temporary = `${file}.${randomUUID()}.tmp`
  try {
    await fs.mkdir(path.dirname(file), { recursive: true })
    await fs.writeFile(temporary, png)
    await fs.rename(temporary, file)
  } finally {
    await fs.unlink(temporary).catch(() => {})
  }
}

/** Image names that have a stored mask, in project order. */
export async function listMaskNames(dir: string, project: AnyAnnotationProject): Promise<Set<string>> {
  const names = await fs.readdir(masksDir(dir, project.id)).catch((error: NodeJS.ErrnoException) => {
    if (error.code === 'ENOENT') return [] as string[]
    throw error
  })
  const hashes = new Set(names.filter(n => n.endsWith('.png')).map(n => n.slice(0, -4)))
  return new Set(
    project.images
      .filter(image => hashes.has(createHash('sha1').update(image.name).digest('hex')))
      .map(image => image.name),
  )
}

/** Same tmp-then-rename pattern as the project POST: a crash mid-write cannot leave half a file. */
async function writeJsonAtomic(file: string, value: unknown) {
  const temporary = `${file}.${randomUUID()}.tmp`
  try {
    await fs.writeFile(temporary, JSON.stringify(value, null, 2), 'utf8')
    await fs.rename(temporary, file)
  } finally {
    await fs.unlink(temporary).catch(() => {})
  }
}

async function readMetaFile(dir: string, id: string): Promise<Partial<AnnotationSetMeta> | null> {
  try {
    const raw = JSON.parse(await fs.readFile(metaPath(dir, id), 'utf8'))
    return raw && typeof raw === 'object' ? raw : null
  } catch {
    return null
  }
}

/**
 * Resolve the effective meta for a set. Missing/corrupt sidecars fall back to
 * the project file's timestamps (status active), then the auto-archive rule is
 * applied lazily and persisted so the state is stable afterwards.
 */
async function effectiveMeta(
  dir: string,
  id: string,
  times: { mtime: Date; birthtime: Date },
): Promise<AnnotationSetMeta> {
  const stored = await readMetaFile(dir, id)
  let meta: AnnotationSetMeta = {
    status: stored?.status === 'archived' ? 'archived' : 'active',
    activeSince: typeof stored?.activeSince === 'string' ? stored.activeSince : times.mtime.toISOString(),
    createdAt: typeof stored?.createdAt === 'string' ? stored.createdAt : (times.birthtime || times.mtime).toISOString(),
    ...(stored?.status === 'archived' && typeof stored.archivedAt === 'string'
      ? { archivedAt: stored.archivedAt, archivedReason: stored.archivedReason === 'manual' ? 'manual' : 'auto' }
      : {}),
    ...(typeof stored?.imageFolder === 'string' ? { imageFolder: stored.imageFolder } : {}),
  }
  if (meta.status === 'active' && Date.now() - Date.parse(meta.activeSince) > ARCHIVE_AFTER_DAYS * 86400e3) {
    meta = { ...meta, status: 'archived', archivedAt: new Date().toISOString(), archivedReason: 'auto' }
    await writeJsonAtomic(metaPath(dir, id), meta)
  }
  return meta
}

/** Read a project JSON, validating it against the shared schema. */
export async function readAnnotationProject(dir: string, id: string): Promise<AnyAnnotationProject> {
  return parseAnyProject(JSON.parse(await fs.readFile(projectPath(dir, id), 'utf8')))
}

/** Read the project plus its effective lifecycle meta (applies lazy auto-archive). */
export async function readAnnotationSet(
  dir: string,
  id: string,
): Promise<{ project: AnyAnnotationProject; meta: AnnotationSetMeta; modified: string; raw: string }> {
  const file = projectPath(dir, id)
  const [raw, stats] = await Promise.all([fs.readFile(file, 'utf8'), fs.stat(file)])
  return {
    project: parseAnyProject(JSON.parse(raw)),
    meta: await effectiveMeta(dir, id, stats),
    modified: stats.mtime.toISOString(),
    raw,
  }
}

async function summarize(
  dir: string,
  id: string,
  project: AnyAnnotationProject,
  meta: AnnotationSetMeta,
  modified: string,
  imagesRootFor?: (imageFolder?: string) => string | undefined,
): Promise<AnnotationSetSummary> {
  const segmentation = project.format === 'autotrain-segmentation'
  // For segmentation sets "instances" counts stored mask files.
  const instances = segmentation
    ? (await fs.readdir(masksDir(dir, id)).catch(() => [] as string[])).filter(n => n.endsWith('.png')).length
    : project.images.reduce((total, image) => total + image.objects.length, 0)
  return {
    id,
    name: project.name,
    kind: segmentation ? 'segmentation' : 'localization',
    images: project.images.length,
    reviewedImages: project.images.filter(image => image.reviewed).length,
    instances,
    labels: segmentation ? project.classes.length - 1 : project.labels.length,
    status: meta.status,
    activeSince: meta.activeSince,
    archiveAt: meta.status === 'active'
      ? new Date(Date.parse(meta.activeSince) + ARCHIVE_AFTER_DAYS * 86400e3).toISOString()
      : undefined,
    archivedAt: meta.archivedAt,
    archivedReason: meta.archivedReason,
    createdAt: meta.createdAt,
    modified,
    imageFolder: meta.imageFolder,
    imagesRoot: imagesRootFor?.(meta.imageFolder),
  }
}

export async function listAnnotationSets(
  userId: string,
  options: { status?: AnnotationSetStatus | 'all'; q?: string } = {},
  imagesRootFor?: (imageFolder?: string) => string | undefined,
): Promise<AnnotationSetSummary[]> {
  const dir = projectsDir(userId)
  const files = await fs.readdir(dir).catch((error: NodeJS.ErrnoException) => {
    if (error.code === 'ENOENT') return []
    throw error
  })
  const ids = files
    .filter(file => file.endsWith('.json') && !file.endsWith('.meta.json'))
    .map(file => file.slice(0, -5))
    .filter(validId)
  const sets = await Promise.all(ids.map(async id => {
    const { project, meta, modified } = await readAnnotationSet(dir, id)
    return summarize(dir, id, project, meta, modified, imagesRootFor)
  }))
  const status = options.status ?? 'active'
  const q = options.q?.trim().toLowerCase() || ''
  return sets
    .filter(set => (status === 'all' || set.status === status) && (!q || set.name.toLowerCase().includes(q)))
    .sort((a, b) => b.modified.localeCompare(a.modified))
}

/**
 * Save a project JSON atomically and mark the set active — a save restarts the
 * auto-archive countdown and re-activates an archived set.
 */
export async function saveAnnotationSet(dir: string, project: AnyAnnotationProject) {
  const id = project.id
  const file = projectPath(dir, id)
  const previous = await fs.stat(file).then(stats => stats, () => null)
  await writeJsonAtomic(file, project)
  const stored = await readMetaFile(dir, id)
  const meta: AnnotationSetMeta = {
    status: 'active',
    activeSince: new Date().toISOString(),
    createdAt: typeof stored?.createdAt === 'string'
      ? stored.createdAt
      : (previous?.birthtime || new Date()).toISOString(),
    // Saving must not drop the server image link written by PATCH.
    ...(typeof stored?.imageFolder === 'string' ? { imageFolder: stored.imageFolder } : {}),
  }
  await writeJsonAtomic(metaPath(dir, id), meta)
}

/** Manual archive / activate. Activating restarts the auto-archive countdown. */
export async function setAnnotationSetStatus(dir: string, id: string, status: AnnotationSetStatus) {
  const stats = await fs.stat(projectPath(dir, id))
  const meta = await effectiveMeta(dir, id, stats)
  const next: AnnotationSetMeta = status === 'archived'
    ? { ...meta, status, archivedAt: new Date().toISOString(), archivedReason: 'manual' }
    : { ...meta, status, archivedAt: undefined, archivedReason: undefined, activeSince: new Date().toISOString() }
  await writeJsonAtomic(metaPath(dir, id), next)
  return next
}

/** Set or update the relative server image folder link on the meta sidecar. */
export async function setAnnotationSetImageFolder(dir: string, id: string, imageFolder: string) {
  const stats = await fs.stat(projectPath(dir, id))
  const meta = await effectiveMeta(dir, id, stats)
  const next: AnnotationSetMeta = { ...meta, imageFolder }
  await writeJsonAtomic(metaPath(dir, id), next)
  return next
}

/** Rename rewrites the project JSON atomically (the schema owns the name). */
export async function renameAnnotationSet(dir: string, id: string, name: string) {
  const project = parseAnyProject({
    ...JSON.parse(await fs.readFile(projectPath(dir, id), 'utf8')),
    name,
  })
  await writeJsonAtomic(projectPath(dir, id), project)
}

export async function deleteAnnotationSet(dir: string, id: string) {
  const file = projectPath(dir, id)
  const masks = masksDir(dir, id)
  if (!isInside(dir, file) || !isInside(dir, masks)) throw new Error('Invalid annotation project path')
  await fs.unlink(file)
  await fs.unlink(metaPath(dir, id)).catch(() => {})
  await fs.rm(masks, { recursive: true, force: true }).catch(() => {})
}
