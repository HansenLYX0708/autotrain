import { createHash } from 'node:crypto'
import { createReadStream, promises as fs } from 'node:fs'
import path from 'node:path'
import { readAnnotationSet, validId } from './annotation-store'
import { isInside } from './safe-path'

export async function fileHash(file: string) {
  const hash = createHash('sha256')
  for await (const bytes of createReadStream(file)) hash.update(bytes)
  return hash.digest('hex')
}

export async function reviewProgress(dir: string, set: string) {
  const h = createHash('sha256').update('agenttest:' + set).digest('hex')
  const id = `${h.slice(0,8)}-${h.slice(8,12)}-4${h.slice(13,16)}-a${h.slice(17,20)}-${h.slice(20,32)}`
  if (!validId(id)) throw new Error('Invalid project')
  const source = JSON.parse(await fs.readFile(path.join(dir,`${id}.source.json`),'utf8'))
  const { project, modified, raw } = await readAnnotationSet(dir,id)
  const hashes = project.images.map(image => path.parse(image.name).name).sort()
  if (source.set !== set || project.format !== 'autotrain-localization' ||
      JSON.stringify(hashes) !== JSON.stringify([...source.images].sort())) throw new Error('Selection changed')
  return { set, id, modified, hashes, reviewed: project.images.filter(x=>x.reviewed).length,
    annotation: createHash('sha256').update(raw).digest('hex') }
}

// Inspect registered COCO indexes, not a directory listing. A copied but unindexed file is not a training sample.
export async function verifySplit(root: string, anno: string, images: string, wanted: string[]) {
  const base = await fs.realpath(root)
  const index = await fs.realpath(path.resolve(root,anno))
  const folder = await fs.realpath(path.resolve(root,images))
  if (!isInside(base,index) || !isInside(base,folder) || (await fs.stat(index)).size>128*1024**2) throw new Error('Invalid index')
  const raw = await fs.readFile(index)
  const rows = JSON.parse(raw.toString('utf8')).images
  if (!Array.isArray(rows) || !rows.length) throw new Error('Empty split')
  const digest = createHash('sha256').update(raw)
  const hits = new Set<string>()
  for (const row of rows) {
    const file = await fs.realpath(path.resolve(folder,row.file_name))
    if (!isInside(folder,file) || !(await fs.stat(file)).isFile()) throw new Error('Invalid image')
    const sha = await fileHash(file)
    digest.update(sha)
    if (wanted.includes(sha)) hits.add(sha)
  }
  return { digest:digest.digest('hex'), matched:hits.size }
}
