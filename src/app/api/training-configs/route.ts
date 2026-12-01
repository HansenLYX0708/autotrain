import { NextRequest, NextResponse } from "next/server";
import { db } from "@/lib/db";
import { requireAuth, buildUserFilter } from "@/lib/auth";
import { logActivity } from "@/lib/activity-log";

// GET /api/training-configs - Get all training configs (filtered by user for non-admins)
export async function GET(request: NextRequest) {
  try {
    // Check authentication
    const auth = await requireAuth(request);
    if (auth instanceof NextResponse) return auth;

    const { userId, role } = auth;

    const { searchParams } = new URL(request.url);
    const pageParam = searchParams.get("page");
    // `pageSize` is an alias of `limit`; either one switches on pagination.
    const limitParam = searchParams.get("limit") ?? searchParams.get("pageSize");
    const q = searchParams.get("q")?.trim() || "";
    const projectId = searchParams.get("projectId");
    // With no paging params the full list is returned — pages that fetch this
    // route for dropdowns rely on getting every row.
    const paginated = pageParam !== null || limitParam !== null;

    // Build where clause with user filter
    const userFilter = buildUserFilter(userId, role, 'userId');
    const where: Record<string, unknown> = { ...userFilter };

    if (projectId) {
      where.projectId = projectId;
    }
    if (q) {
      where.name = { contains: q };
    }

    const limit = Math.max(1, Math.min(100, parseInt(limitParam ?? "", 10) || 10));
    const page = Math.max(1, parseInt(pageParam ?? "", 10) || 1);

    const include = {
      project: {
        select: {
          id: true,
          name: true,
          framework: true,
        },
      },
      _count: {
        select: { trainingJobs: true },
      },
    } as const;
    const orderBy = { createdAt: "desc" as const };

    const [configs, total] = await Promise.all([
      db.trainingConfig.findMany({
        where,
        orderBy,
        include,
        ...(paginated ? { skip: (page - 1) * limit, take: limit } : {}),
      }),
      db.trainingConfig.count({ where }),
    ]);

    return NextResponse.json({
      data: configs,
      total,
      page: paginated ? page : 1,
      pageSize: paginated ? limit : configs.length,
      pagination: {
        page: paginated ? page : 1,
        limit: paginated ? limit : configs.length,
        total,
        totalPages: paginated ? Math.ceil(total / limit) : 1,
      },
    });
  } catch (error) {
    console.error("Error fetching training configs:", error);
    return NextResponse.json(
      { error: "Failed to fetch training configs" },
      { status: 500 }
    );
  }
}

// POST /api/training-configs - Create a new training config
export async function POST(request: NextRequest) {
  try {
    // Check authentication
    const auth = await requireAuth(request);
    if (auth instanceof NextResponse) return auth;

    const { userId } = auth;
    
    const body = await request.json();

    // Validate required fields
    if (!body.name || !body.projectId) {
      return NextResponse.json(
        { error: "Missing required fields: name and projectId are required" },
        { status: 400 }
      );
    }

    // Check if project exists and user has access
    const project = await db.project.findFirst({
      where: { 
        id: body.projectId,
        userId: userId,
      },
    });

    if (!project) {
      return NextResponse.json(
        { error: "Project not found or access denied" },
        { status: 404 }
      );
    }

    const config = await db.trainingConfig.create({
      data: {
        name: body.name,
        projectId: body.projectId,
        userId: userId,
        epoch: body.epoch ?? 100,
        batchSize: body.batchSize ?? 8,
        baseLr: body.baseLr ?? 0.001,
        momentum: body.momentum ?? 0.9,
        weightDecay: body.weightDecay ?? 0.0005,
        // Scheduler
        scheduler: body.scheduler ?? "CosineDecay",
        warmupEpochs: body.warmupEpochs ?? 5,
        maxEpochs: body.maxEpochs ?? 100,
        // Reader settings
        workerNum: body.workerNum ?? 4,
        evalHeight: body.evalHeight ?? 640,
        evalWidth: body.evalWidth ?? 640,
        // Runtime
        useGpu: body.useGpu ?? true,
        logIter: body.logIter ?? 20,
        // Output
        saveDir: body.saveDir,
        snapshotEpoch: body.snapshotEpoch ?? 1,
        outputDir: body.outputDir,
        weights: body.weights,
        pretrainWeights: body.pretrainWeights,
        // YAML config
        yamlConfig: body.yamlConfig,
      },
    });

    // Log activity
    await logActivity(userId, {
      action: 'import_config',
      entityType: 'config',
      entityId: config.id,
      entityName: config.name,
      details: { projectId: body.projectId, projectName: project.name },
    });

    return NextResponse.json(config, { status: 201 });
  } catch (error) {
    console.error("Error creating training config:", error);
    return NextResponse.json(
      { error: "Failed to create training config" },
      { status: 500 }
    );
  }
}
