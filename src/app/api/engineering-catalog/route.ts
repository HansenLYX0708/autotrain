import { createHash } from 'node:crypto';
import * as path from 'node:path';
import { NextRequest, NextResponse } from 'next/server';
import { requireAuth, buildUserFilter } from '@/lib/auth';
import { db } from '@/lib/db';
import { engineeringAccess } from '@/lib/engineering-access';
import { fingerprints } from '@/lib/engineering-artifacts';
import { validationSummary } from '@/lib/engineering-validation';
import { frameworkMeta } from '@/lib/frameworks';

export async function GET(request: NextRequest) {
  const auth = await requireAuth(request);
  if (auth instanceof NextResponse) return auth;
  const access = await engineeringAccess('catalog');
  if (access instanceof NextResponse) return access;
  const where = buildUserFilter(auth.userId, auth.role);
  const common = { id: true, name: true, updatedAt: true } as const;
  const [config, projects, datasets, models, jobs, deployed, validations] = await db.$transaction([
    db.systemConfig.findFirst({ select: { userDatabasePath: true } }),
    db.project.findMany({ where, select: { ...common, framework: true, status: true } }),
    db.dataset.findMany({ where, select: { ...common, projectId: true, format: true, numTrainImages: true, numEvalImages: true } }),
    db.model.findMany({ where, select: { ...common, projectId: true, architecture: true } }),
    db.trainingJob.findMany({ where, orderBy: { updatedAt: 'desc' }, select: { ...common, projectId: true,
      datasetId: true, modelId: true, configId: true, status: true, currentEpoch: true, totalEpochs: true, yamlConfig: true, outputDir: true,
      user: { select: { username: true } } } }),
    db.deployedModel.findMany({ where, select: { ...common, product: true, framework: true, isActive: true,
      projectId: true, trainingJobId: true } }),
    db.validationJob.findMany({ where: { ...where, ...(auth.role === 'admin' ? {} : { type: { not: 'analysis' } }) },
      orderBy: { updatedAt: 'desc' }, select: { ...common, projectId: true, trainingJobId: true, status: true,
        type: true, resultJson: true } }),
  ]);
  const visible = new Map(projects.map(p => [p.id, p.framework]));
  const budget = { bytes: 8 * 1024 ** 3 };
  const training: Array<Omit<typeof jobs[number], 'user' | 'yamlConfig' | 'outputDir'> & {
    files: Awaited<ReturnType<typeof fingerprints>>['files'];
    indexStatus: string; unit: string; yamlSha256: string | null;
  }> = [];
  for (const { user, yamlConfig, outputDir, ...job } of jobs) {
    const framework = visible.get(job.projectId);
    if (!framework) continue;
    const meta = frameworkMeta(framework);
    const base = config?.userDatabasePath || '';
    const owner = user?.username || '';
    let folder = job.name;
    if (meta.localizationTask) {
      const parent = path.resolve(base, owner, 'jobs');
      folder = outputDir && path.dirname(path.resolve(outputDir)) === parent ? path.basename(outputDir) : '';
    }
    const artifacts = await fingerprints(base, owner, folder, budget);
    training.push({ ...job, files: artifacts.files, indexStatus: artifacts.status,
      unit: meta.stepUnit,
      yamlSha256: yamlConfig ? createHash('sha256').update(yamlConfig).digest('hex') : null });
  }
  const configs = await db.trainingConfig.findMany({where,select:{...common,projectId:true}})
  const data = { schema: 'autotrain-catalog-v1', generated: new Date().toISOString(), projects, configs,
    validations: validations.filter(v => visible.has(v.projectId)).map(validationSummary),
    datasets: datasets.filter(d => visible.has(d.projectId)), models: models.filter(m => visible.has(m.projectId)),
    jobs: training, deployed: deployed.filter(d => !d.projectId || visible.has(d.projectId)) };
  // Preserve aggregate results for older jobs even when the handoff gets large.
  let remaining = 3 * 1024 * 1024;
  let frameBudget = 2 * 1024 * 1024;
  for (const validation of data.validations) {
    validation.frames = validation.frames.filter(frame => {
      const size = Buffer.byteLength(JSON.stringify(frame)) + 1;
      if (size > frameBudget) return false;
      frameBudget -= size;
      return true;
    });
    if (!validation.errors?.length) continue;
    const size = Buffer.byteLength(JSON.stringify(validation.errors));
    if (size <= remaining) remaining -= size;
    else {
      validation.errors = null;
      validation.errorsTruncated = true;
    }
  }
  return NextResponse.json({ success: true, data }, { headers: { 'Cache-Control': 'private, no-store' } });
}
