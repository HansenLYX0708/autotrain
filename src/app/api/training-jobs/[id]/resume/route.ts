import { NextRequest, NextResponse } from "next/server";
import { db } from "@/lib/db";
import { notFoundOrDenied, requireOwnedScope } from "@/lib/auth";
import { getWorkDir, supportsResume } from "@/lib/frameworks";
import { buildResumeCommand } from "@/lib/job-commands";
import { listResumeCheckpoints, resolveJobSaveDir } from "@/lib/job-resume";

/**
 * GET /api/training-jobs/[id]/resume - resume-from-checkpoint preview.
 *
 * Returns the checkpoints the job can actually resume from (the ones carrying
 * optimizer state — see `listResumeCheckpoints`), each with the exact command
 * `PUT {status:"running", resumeFrom}` would run, so the UI shows the real
 * command rather than re-deriving it client-side.
 */
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;

    const scope = await requireOwnedScope(request, id);
    if (scope instanceof NextResponse) return scope;

    const job = await db.trainingJob.findFirst({
      where: scope.where,
      select: {
        id: true,
        status: true,
        outputDir: true,
        command: true,
        project: { select: { framework: true } },
      },
    });
    if (!job) return notFoundOrDenied("Training job");

    const framework = job.project?.framework || "PaddleDetection";
    if (!supportsResume(framework)) {
      return NextResponse.json({
        supported: false,
        saveDir: null,
        checkpoints: [],
        command: null,
      });
    }

    const systemConfig = await db.systemConfig.findFirst();
    const workDir = getWorkDir(framework, systemConfig) || "";
    const saveDir = resolveJobSaveDir(job.outputDir, workDir);

    const checkpoints = saveDir
      ? listResumeCheckpoints(framework, saveDir).map((cp) => ({
          ...cp,
          command: job.command
            ? buildResumeCommand(framework, job.command, cp.path)
            : null,
        }))
      : [];

    return NextResponse.json({
      supported: true,
      saveDir,
      checkpoints,
      command: checkpoints[0]?.command ?? null,
    });
  } catch (error) {
    console.error("Error listing resume checkpoints:", error);
    return NextResponse.json(
      { error: "Failed to list resume checkpoints" },
      { status: 500 }
    );
  }
}
