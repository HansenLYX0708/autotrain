import { NextRequest, NextResponse } from 'next/server';
import { db } from '@/lib/db';
import { notFoundOrDenied, requireOwnedScope, requireAdmin } from '@/lib/auth';
import { randomUUID } from 'crypto';

/**
 * Saved tuning reports. They live inside the job's `resultJson.reports` —
 * analysis output is deliberately report-only: nothing written here ever
 * reaches deployment, inference, or export.
 */

interface AnalysisResultJson {
  taskKind?: string;
  reports?: Array<Record<string, unknown>>;
  [k: string]: unknown;
}

async function requireAnalysisJob(request: NextRequest, id: string) {
  const auth = await requireAdmin(request);
  if (auth instanceof NextResponse) return { error: auth };
  const scope = await requireOwnedScope(request, id);
  if (scope instanceof NextResponse) return { error: scope };
  const job = await db.validationJob.findFirst({ where: scope.where });
  if (!job || job.type !== 'analysis') {
    return { error: notFoundOrDenied('Analysis job') };
  }
  return { scope, job };
}

function parseResult(job: { resultJson: string | null }): AnalysisResultJson {
  try {
    return job.resultJson ? (JSON.parse(job.resultJson) as AnalysisResultJson) : {};
  } catch {
    return {};
  }
}

const isFiniteNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function validateParams(params: unknown): params is Record<string, { scoreThreshold: number; minArea: number; minSide: number; nmsIou: number | null }> {
  if (!params || typeof params !== 'object' || Array.isArray(params)) return false;
  for (const [k, v] of Object.entries(params as Record<string, unknown>)) {
    if (!/^\d+$/.test(k)) return false;
    if (!v || typeof v !== 'object') return false;
    const p = v as Record<string, unknown>;
    if (!isFiniteNum(p.scoreThreshold) || p.scoreThreshold < 0 || p.scoreThreshold > 1) return false;
    if (!isFiniteNum(p.minArea) || p.minArea < 0) return false;
    if (!isFiniteNum(p.minSide) || p.minSide < 0) return false;
    if (p.nmsIou !== null && !(isFiniteNum(p.nmsIou) && p.nmsIou > 0 && p.nmsIou <= 1)) return false;
  }
  return true;
}

// POST /api/validation-jobs/[id]/analysis/reports - append a saved report
export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const access = await requireAnalysisJob(request, id);
    if (access.error) return access.error;

    const body = await request.json();
    if (typeof body?.name !== 'string' || !body.name.trim()) {
      return NextResponse.json({ success: false, error: 'name is required' }, { status: 400 });
    }
    if (!isFiniteNum(body.matchIou) || body.matchIou <= 0 || body.matchIou > 1) {
      return NextResponse.json({ success: false, error: 'matchIou must be in (0, 1]' }, { status: 400 });
    }
    if (!isFiniteNum(body.drawThreshold) || body.drawThreshold < 0 || body.drawThreshold > 1) {
      return NextResponse.json({ success: false, error: 'drawThreshold must be in [0, 1]' }, { status: 400 });
    }
    if (!validateParams(body.params)) {
      return NextResponse.json({ success: false, error: 'params has an invalid shape' }, { status: 400 });
    }
    if (body.summary !== undefined && (typeof body.summary !== 'object' || body.summary === null)) {
      return NextResponse.json({ success: false, error: 'summary must be an object' }, { status: 400 });
    }

    const result = parseResult(access.job);
    const reports = Array.isArray(result.reports) ? result.reports : [];
    const report = {
      id: randomUUID(),
      name: body.name.trim().slice(0, 200),
      notes: typeof body.notes === 'string' ? body.notes.slice(0, 2000) : null,
      createdAt: new Date().toISOString(),
      userId: access.scope.userId,
      matchIou: body.matchIou,
      drawThreshold: body.drawThreshold,
      params: body.params,
      summary: body.summary ?? null,
    };
    result.reports = [...reports, report];

    await db.validationJob.update({
      where: { id },
      data: { resultJson: JSON.stringify(result) },
    });
    return NextResponse.json({ success: true, data: report }, { status: 201 });
  } catch (error) {
    console.error('Error saving analysis report:', error);
    return NextResponse.json({ success: false, error: 'Failed to save report' }, { status: 500 });
  }
}

// DELETE /api/validation-jobs/[id]/analysis/reports?reportId= - remove a report
export async function DELETE(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const access = await requireAnalysisJob(request, id);
    if (access.error) return access.error;

    const reportId = new URL(request.url).searchParams.get('reportId');
    if (!reportId) {
      return NextResponse.json({ success: false, error: 'reportId is required' }, { status: 400 });
    }

    const result = parseResult(access.job);
    const reports = Array.isArray(result.reports) ? result.reports : [];
    const next = reports.filter((r) => r.id !== reportId);
    if (next.length === reports.length) {
      return NextResponse.json({ success: false, error: 'Report not found' }, { status: 404 });
    }
    result.reports = next;

    await db.validationJob.update({
      where: { id },
      data: { resultJson: JSON.stringify(result) },
    });
    return NextResponse.json({ success: true });
  } catch (error) {
    console.error('Error deleting analysis report:', error);
    return NextResponse.json({ success: false, error: 'Failed to delete report' }, { status: 500 });
  }
}
