import { NextRequest, NextResponse } from 'next/server';
import { db } from '@/lib/db';
import { notFoundOrDenied, requireOwnedScope, requireAdmin } from '@/lib/auth';
import { existsSync, readFileSync } from 'fs';
import { join } from 'path';

/**
 * GET /api/validation-jobs/[id]/analysis
 *
 * Serves the `analysis.json` snapshot a completed `analysis` validation job
 * wrote under its `--output_eval` directory. Everything the threshold-tuning
 * page needs (GT, detections, effective params) is inside that file, so this
 * route just streams it back.
 */
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const auth = await requireAdmin(request);
    if (auth instanceof NextResponse) return auth;
    const { id } = await params;
    const scope = await requireOwnedScope(request, id);
    if (scope instanceof NextResponse) return scope;

    const job = await db.validationJob.findFirst({ where: scope.where });
    if (!job || job.type !== 'analysis') {
      return notFoundOrDenied('Analysis job');
    }
    if (job.status !== 'completed') {
      return NextResponse.json(
        { success: false, error: `Analysis job is ${job.status}` },
        { status: 404 }
      );
    }
    const analysisPath = job.resultPath ? join(job.resultPath, 'analysis.json') : null;
    if (!analysisPath || !existsSync(analysisPath)) {
      return NextResponse.json(
        { success: false, error: 'analysis.json missing on disk' },
        { status: 404 }
      );
    }
    return new NextResponse(readFileSync(analysisPath, 'utf-8'), {
      headers: { 'Content-Type': 'application/json' },
    });
  } catch (error) {
    console.error('Error serving analysis snapshot:', error);
    return NextResponse.json(
      { success: false, error: 'Failed to load analysis' },
      { status: 500 }
    );
  }
}
