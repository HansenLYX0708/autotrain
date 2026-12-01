import { createHash, randomUUID } from 'crypto'
import fs from 'fs/promises'
import path from 'path'
import { z } from 'zod'
import { db } from './db'
import { frameworkMeta } from './frameworks'
import { toSafeSlug, isInside } from './safe-path'
import { generateDatasetYaml } from './dataset-yaml'
import { listMaskNames, maskPath, projectsDir, readAnnotationSet } from './annotation-store'
import { decodePng } from './paletted-png'
import { buildSegNameMap, IGNORE_INDEX, type SegImage, type SegProject } from './segmentation-annotations'
import { defaultTrainingParams, generateTrainingYaml, parseTrainingParams, trainingParamsToColumns } from './training-yaml'
import { defaultModelParams, generateModelYaml, parseModelParams, modelParamsToColumns } from './model-yaml'

export const segmentationImportSchema = z.object({
  annotationProjectId: z.string().uuid(),
  imagesRoot: z.string().min(1),
  name: z.string().trim().min(1).max(100),
  framework: z.enum(['PaddleSeg', 'TorchSeg']),
  onlyReviewed: z.boolean().default(true),
  splitMode: z.enum(['random', 'existing']).default('random'),
  trainRatio: z.number().min(0.5).max(0.95).default(0.8),
  seed: z.number().int().min(0).max(2147483647).default(0),
  createConfigs: z.enum(['dataset', 'all']).default('dataset'),
  preview: z.boolean().default(true),
  sourceRevision: z.string().optional(),
})
export type SegmentationImportOptions = z.infer<typeof segmentationImportSchema>

type Split = 'train' | 'val' | 'test'

/**
 * Included = project images that have a stored mask (and are reviewed when
 * `onlyReviewed`). `random` is a group-aware seeded shuffle: images sharing a
 * non-empty `group` move as one unit and neither train nor val ends up empty
 * when more than one unit exists (annotate.py write_lists rule). `existing`
 * takes each image's saved split and refuses unassigned included images.
 */
export async function selectSegmentationData(
  project: SegProject,
  maskNames: Set<string>,
  options: Pick<SegmentationImportOptions, 'onlyReviewed' | 'splitMode' | 'trainRatio' | 'seed'>,
) {
  const noMask: string[] = []
  const unreviewed: string[] = []
  const included: SegImage[] = []
  for (const image of project.images) {
    if (!maskNames.has(image.name)) { noMask.push(image.name); continue }
    if (options.onlyReviewed && !image.reviewed) { unreviewed.push(image.name); continue }
    included.push(image)
  }
  const errors: string[] = []
  const splits: Record<Split, SegImage[]> = { train: [], val: [], test: [] }
  if (options.splitMode === 'existing') {
    const unassigned = included.filter(image => image.split === 'unassigned').map(image => image.name)
    if (unassigned.length) errors.push(`Included images without a split: ${unassigned.slice(0, 20).join(', ')}${unassigned.length > 20 ? ` (+${unassigned.length - 20} more)` : ''}`)
    for (const image of included) if (image.split !== 'unassigned') splits[image.split].push(image)
  } else {
    // Group-aware units: non-empty groups stay together; ungrouped images are single units.
    const units = new Map<string, SegImage[]>()
    for (const image of included) {
      const key = image.group || `image:${image.name}`
      units.set(key, [...(units.get(key) ?? []), image])
    }
    const hash = (unit: string) => createHash('sha256').update(`${options.seed}:${unit}`).digest('hex')
    const ordered = [...units.keys()].sort((a, b) => hash(a).localeCompare(hash(b)))
    let cut = Math.floor(ordered.length * options.trainRatio)
    if (ordered.length > 1) cut = Math.min(Math.max(cut, 1), ordered.length - 1)
    const trainUnits = new Set(ordered.slice(0, cut))
    for (const [key, images] of units) splits[trainUnits.has(key) ? 'train' : 'val'].push(...images)
  }
  return {
    included,
    splits,
    report: {
      sourceImages: project.images.length,
      includedImages: included.length,
      excluded: { noMask, unreviewed },
      splitCounts: Object.fromEntries((['train', 'val', 'test'] as const).map(split => [split, splits[split].length])),
      numClasses: project.classes.length,
      classes: project.classes,
      errors,
    },
  }
}

/** Decode a stored mask and count pixels per class (255 reported separately). */
async function pixelStats(dir: string, id: string, names: string[], numClasses: number) {
  const counts = new Array<number>(numClasses).fill(0)
  const imageCount = new Array<number>(numClasses).fill(0)
  let ignored = 0
  let decoded = 0
  for (const name of names) {
    try {
      const mask = decodePng(await fs.readFile(maskPath(dir, id, name)))
      if (mask.kind !== 'indexed') continue
      decoded++
      const present = new Set<number>()
      for (const v of mask.data) {
        if (v === IGNORE_INDEX) { ignored++; continue }
        if (v < numClasses) { counts[v]++; present.add(v) }
      }
      for (const v of present) imageCount[v]++
    } catch { /* corrupt masks count as unreadable, reported by callers via errors */ }
  }
  return { counts, imageCount, ignored, decoded }
}

/** Called only after admin authentication. Stored masks/images are read-only. */
export async function importSegmentationDataset(userId: string, options: SegmentationImportOptions) {
  if (!path.isAbsolute(options.imagesRoot)) throw new Error('Images root must be an absolute directory.')
  const dir = projectsDir(userId)
  const stored = await readAnnotationSet(dir, options.annotationProjectId)
  if (stored.meta.status === 'archived') throw new Error('Annotation set is archived; reactivate it on the Annotation page first.')
  if (stored.project.format !== 'autotrain-segmentation') throw new Error('This is a localization set; use Import localization annotations instead.')
  const project = stored.project
  const sourceRevision = createHash('sha256').update(stored.raw).digest('hex')
  const imagesRoot = path.resolve(options.imagesRoot)
  const maskNames = await listMaskNames(dir, project)
  const selected = await selectSegmentationData(project, maskNames, options)

  const nameMap = buildSegNameMap(selected.included.map(image => image.name))
  const errors = [...selected.report.errors]
  // Every included image must exist under the root; report the missing ones.
  for (const image of selected.included) {
    const source = path.join(imagesRoot, ...image.name.split('/'))
    if (!isInside(imagesRoot, source)) errors.push(`Image path escapes the images root: ${image.name}`)
    else if (!await fs.stat(source).then(() => true, () => false)) errors.push(`Missing source image: ${image.name}`)
  }
  const stats = await pixelStats(dir, project.id, selected.included.map(i => i.name), project.classes.length)
  const classStats = project.classes.map((name, i) => ({ id: i, name, count: stats.counts[i], imageCount: stats.imageCount[i] }))
  const report = {
    ...selected.report, errors, sourceRevision,
    classStats, ignorePixels: stats.ignored, masksRead: stats.decoded,
    imagesRoot, sourcePath: path.join(dir, `${project.id}.json`),
  }
  if (options.preview) return { preview: true, report }
  if (!options.sourceRevision || options.sourceRevision !== sourceRevision) throw new Error('Annotations changed or were not previewed. Preview this import again.')
  if (errors.length) throw new Error(`Import checks failed:\n${errors.slice(0, 20).join('\n')}`)
  if (!selected.included.length) throw new Error('No images with masks were selected for import.')
  if (!selected.splits.train.length || !selected.splits.val.length) throw new Error('The import needs at least one train and one val image.')

  const user = await db.user.findUniqueOrThrow({ where: { id: userId } })
  const system = await db.systemConfig.findFirstOrThrow()
  if (!system.userDatabasePath) throw new Error('Configure dataset storage in Settings.')
  const slug = `${toSafeSlug(options.name, 'segmentation')}-${randomUUID().slice(0, 8)}`
  const userRoot = path.resolve(system.userDatabasePath, user.username)
  const container = path.join(userRoot, 'PaddleSeg')
  const target = path.join(container, slug)
  const dataDir = path.join(target, 'data')
  if (!isInside(path.resolve(system.userDatabasePath), userRoot) || !isInside(userRoot, target)) throw new Error('Invalid managed dataset path.')

  await fs.mkdir(container, { recursive: true })
  const temporary = await fs.mkdtemp(path.join(container, '.import-'))
  let imported = false
  let moved = false
  try {
    const outImages = path.join(temporary, 'data', 'JPEGImages')
    const outMasks = path.join(temporary, 'data', 'Annotations')
    await fs.mkdir(outImages, { recursive: true })
    await fs.mkdir(outMasks, { recursive: true })
    const lines: Record<Split, string[]> = { train: [], val: [], test: [] }
    for (const image of selected.included) {
      const names = nameMap.get(image.name)!
      const source = path.join(imagesRoot, ...image.name.split('/'))
      if (!isInside(imagesRoot, source)) throw new Error(`Image path escapes the images root: ${image.name}`)
      await fs.copyFile(source, path.join(outImages, names.image))
      await fs.copyFile(maskPath(dir, project.id, image.name), path.join(outMasks, names.mask))
      const split = (['train', 'val', 'test'] as const).find(s => selected.splits[s].includes(image))!
      lines[split].push(`JPEGImages/${names.image} Annotations/${names.mask}`)
    }
    const dataRoot = path.join(temporary, 'data')
    for (const split of ['train', 'val', 'test'] as const) {
      if (split === 'test' && !lines.test.length) continue
      await fs.writeFile(path.join(dataRoot, `${split}.txt`), lines[split].join('\n') + '\n', 'utf8')
    }
    await fs.writeFile(path.join(dataRoot, 'class_names.txt'), project.classes.join('\n') + '\n', 'utf8')
    await fs.writeFile(path.join(dataRoot, 'autotrain_template.json'), JSON.stringify({
      format: 'autotrain-template', version: 1, classes: project.classes,
      ignoreIndex: IGNORE_INDEX, sourceSet: { id: project.id, name: project.name },
    }, null, 2), 'utf8')
    await fs.writeFile(path.join(temporary, 'import-report.json'), JSON.stringify(report, null, 2), 'utf8')
    await fs.rename(temporary, target)
    moved = true

    const task = frameworkMeta(options.framework).defaultTask
    const datasetYaml = generateDatasetYaml({
      name: slug, format: 'PaddleSeg', numClasses: project.classes.length,
      datasetDir: dataDir, trainImagePath: '', trainAnnoPath: 'train.txt',
      evalImagePath: '', evalAnnoPath: 'val.txt', task, framework: options.framework,
    })
    const datasetOnly = options.createConfigs === 'dataset'
    const modelParams = datasetOnly ? null : { ...defaultModelParams(options.framework), numClasses: project.classes.length }
    const modelYaml = modelParams ? generateModelYaml(options.framework, modelParams) : null
    const trainingParams = datasetOnly ? null : defaultTrainingParams(options.framework)
    const trainingYaml = trainingParams ? generateTrainingYaml(options.framework, trainingParams) : null
    const records = await db.$transaction(async tx => {
      const record = await tx.project.create({ data: {
        name: slug, description: `Imported segmentation annotations: ${options.name}.`,
        framework: options.framework, task, userId,
      } })
      const dataset = await tx.dataset.create({ data: {
        name: slug, description: `Excluded ${report.excluded.noMask.length} images without masks and ${report.excluded.unreviewed.length} unreviewed. See import-report.json.`,
        projectId: record.id, userId, format: 'PaddleSeg',
        datasetDir: dataDir, trainImagePath: '', trainAnnoPath: 'train.txt',
        evalImagePath: '', evalAnnoPath: 'val.txt',
        numClasses: project.classes.length, numAnnotations: 0,
        numTrainImages: selected.splits.train.length, numEvalImages: selected.splits.val.length,
        classStats: JSON.stringify({ train: classStats, eval: [], sampledMasks: stats.decoded }),
        yamlConfig: datasetYaml,
      } })
      if (datasetOnly) return { project: record, dataset, model: null, trainingConfig: null }
      const model = await tx.model.create({ data: {
        ...modelParamsToColumns({ ...modelParams!, ...parseModelParams(options.framework, modelYaml!) }),
        projectId: record.id, userId, name: `${slug}-model`, yamlConfig: modelYaml!,
      } })
      const trainingConfig = await tx.trainingConfig.create({ data: {
        ...trainingParamsToColumns(options.framework, { ...trainingParams!, ...parseTrainingParams(options.framework, trainingYaml!) }),
        projectId: record.id, userId, name: `${slug}-training`, yamlConfig: trainingYaml!,
      } })
      return { project: record, dataset, model, trainingConfig }
    })
    imported = true
    return { preview: false, report, ...records }
  } finally {
    // Once renamed into place, a DB failure must remove `target`, not the temp dir.
    if (!imported && moved && isInside(container, target)) await fs.rm(target, { recursive: true, force: true })
    if (!imported && !moved) await fs.rm(temporary, { recursive: true, force: true })
  }
}
