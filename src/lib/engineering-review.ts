import { createHash } from 'node:crypto'
import { mkdir, rmdir, writeFile, unlink } from 'node:fs/promises'
import path from 'node:path'
import sharp from 'sharp'
import { z } from 'zod'
import { projectPath, resolveAnnotationImagesRoot } from './annotation-store'
import { projectSchema, type AnnotationImage } from './localization-annotations'

const hash = z.string().regex(/^[a-f0-9]{64}$/)
const manifest = z.object({
  source: z.literal('agenttest-review-v1'),
  set: hash, model: hash, drill: z.boolean(),
  name: z.string().trim().min(1).max(80),
  labels: z.array(z.string().trim().min(1).max(100)).min(1).max(200),
  images: z.array(hash).min(1).max(128),
}).strict()

async function dimensions(bytes: Buffer) {
  // libvips builds on Windows do not consistently include a BMP loader.
  if (bytes.toString('ascii', 0, 2) === 'BM') {
    const width = bytes.readInt32LE(18), height = Math.abs(bytes.readInt32LE(22))
    const bits = bytes.readUInt16LE(28), offset = bytes.readUInt32LE(10)
    if (bytes.readUInt32LE(14) < 40 || offset < 54 || width <= 0 || !height || width * height > 16000000 ||
        ![1, 4, 8, 16, 24, 32].includes(bits) || bytes.readUInt32LE(30) !== 0 ||
        offset + Math.ceil(width * bits / 32) * 4 * height > bytes.length) throw new Error('Invalid BMP')
    return { width, height, ext: 'bmp' }
  }
  const image = sharp(bytes, { limitInputPixels: 16000000 })
  const { width, height, format } = await image.metadata()
  if (!width || !height || !['png', 'jpeg'].includes(format)) throw new Error('Invalid image')
  await image.stats()
  return { width, height, ext: format === 'png' ? 'png' : 'jpg' }
}

export async function importReview(form: FormData, dir: string, base: string, username: string) {
  const data = manifest.parse(JSON.parse(String(form.get('manifest'))))
  const files = form.getAll('image')
  if (files.length !== data.images.length || new Set(data.images).size !== files.length ||
      !path.isAbsolute(base) || !username || /[\\/:]/.test(username) || /^\.+$/.test(username)) throw new Error('Invalid selection')
  // A repeated handoff must never overwrite work already annotated by this owner.
  const h = createHash('sha256').update('agenttest:' + data.set).digest('hex')
  const id = `${h.slice(0,8)}-${h.slice(8,12)}-4${h.slice(13,16)}-a${h.slice(17,20)}-${h.slice(20,32)}`
  const imageFolder = `agenttest-${id}`
  const root = resolveAnnotationImagesRoot(base, username, imageFolder)
  if (!root) throw new Error('Invalid image root')
  await mkdir(dir, { recursive: true })
  await mkdir(path.dirname(root), { recursive: true })
  await mkdir(root)
  const created: string[] = []
  async function create(file: string, bytes: Buffer | string) {
    await writeFile(file, bytes, { flag: 'wx' })
    created.push(file)
  }
  try {
    const images: AnnotationImage[] = []
    let total = 0
    for (const [i, file] of files.entries()) {
      if (typeof file === 'string' || !file.size || file.size > 64 * 1024 ** 2 ||
          (total += file.size) > 512 * 1024 ** 2) throw new Error('Invalid size')
      const bytes = Buffer.from(await file.arrayBuffer())
      const digest = createHash('sha256').update(bytes).digest('hex')
      if (digest !== data.images[i]) throw new Error('Image changed')
      const { width, height, ext } = await dimensions(bytes)
      const name = `${digest}.${ext}`
      await create(path.join(root, name), bytes)
      images.push({ name, width, height, objects: [], reviewed: false, split: 'unassigned', group: '' })
    }
    const project = projectSchema.parse({
      format: 'autotrain-localization', version: 1, id, name: (data.drill ? '[Drill] ' : '') + data.name,
      images, labels: data.labels, keypointNames: [],
    })
    const now = new Date().toISOString()
    await create(path.join(dir, `${id}.source.json`), JSON.stringify(data))
    await create(path.join(dir, `${id}.meta.json`), JSON.stringify({ status: 'active', activeSince: now, createdAt: now, imageFolder }))
    // Publish the discoverable project last.
    await create(projectPath(dir, id), JSON.stringify(project))
    return { id, images: images.length, set: data.set }
  } catch (error) {
    for (const file of created) await unlink(file).catch(() => {})
    await rmdir(root).catch(() => {})
    throw error
  }
}
