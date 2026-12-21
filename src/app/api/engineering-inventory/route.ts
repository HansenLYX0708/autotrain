import type { Stats } from 'node:fs';
import { stat } from 'node:fs/promises';
import { NextRequest, NextResponse } from 'next/server';
import { z } from 'zod';
import { version } from '../../../../package.json';
import { requireAdmin } from '@/lib/auth';
import { db } from '@/lib/db';
import { engineeringAccess } from '@/lib/engineering-access';
import { resolveDatasetRoot } from '@/lib/dataset-paths';
import { FRAMEWORK_META, getWorkDir, resolvePythonPath } from '@/lib/frameworks';
import { getNvidiaGpuInfo } from '@/lib/nvidia-gpu';

const scope = z.object({
  projects: z.array(z.string().min(1).max(256)).min(1).max(500),
  gpus: z.array(z.string().regex(/^(0|[1-9]|[1-5]\d|6[0-3])$/)).min(1).max(64),
});

export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request);
  if (auth instanceof NextResponse) return auth;
  const access = await engineeringAccess('inventory');
  if (access instanceof NextResponse) return access;
  const input = scope.safeParse(await request.json().catch(() => null));
  if (!input.success) return NextResponse.json({ success: false, error: 'Invalid scope' }, { status: 400 });
  const { gpus } = input.data;
  const projects = input.data.projects.filter(id => access.datasetProjects === null || access.datasetProjects.includes(id));
  const [config, devices, rows] = await Promise.all([
    db.systemConfig.findFirst(),
    getNvidiaGpuInfo(),
    db.dataset.findMany({
      where: { projectId: { in: projects } }, orderBy: { id: 'asc' }, take: 1001,
      select: { id: true, name: true, projectId: true, datasetDir: true, user: { select: { username: true } } },
    }),
  ]);
  const checks = new Map<string, Promise<Stats | undefined>>();
  function check(file: string) {
    if (!checks.has(file)) checks.set(file, stat(file).catch(() => undefined));
    return checks.get(file);
  }
  const environments = await Promise.all(Object.keys(FRAMEWORK_META).flatMap(framework =>
    [...new Set(gpus)].map(async gpu => {
      const { pythonPath } = resolvePythonPath(framework, gpu, config);
      const repo = getWorkDir(framework, config) || null;
      return { framework, gpu, pythonPath, repo,
        pythonFound: pythonPath ? !!(await check(pythonPath))?.isFile() : null,
        repoFound: repo ? !!(await check(repo))?.isDirectory() : null };
    })));
  const storage = projects.length ? config?.userDatabasePath || null : null;
  const datasets = rows.slice(0, 1000).map(({ id, name, projectId, datasetDir, user }) => ({
    id, name, projectId, root: resolveDatasetRoot(datasetDir, storage, user?.username),
  }));
  const data = { version, platform: process.platform, nodeVersion: process.version, storage,
    devices: devices.filter(d => gpus.includes(String(d.id))), environments, datasets, truncated: rows.length > 1000 };
  return NextResponse.json({ success: true, data }, { headers: { 'Cache-Control': 'private, no-store' } });
}
