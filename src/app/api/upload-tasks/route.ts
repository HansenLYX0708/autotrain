import { NextRequest, NextResponse } from "next/server";
import { requireAuth } from "@/lib/auth";
import { db } from "@/lib/db";
import { serializeTask, taskScope } from "@/lib/upload-tasks";
import { markInterruptedServerTasks } from "@/lib/upload-server-runner";

export const runtime = "nodejs";

const ACTIVE_STATUSES = ["pending", "uploading", "finalizing"];

// GET /api/upload-tasks?page=1&pageSize=20[&userId=<id> (admin only)]
export async function GET(request: NextRequest) {
  try {
    const auth = await requireAuth(request);
    if (auth instanceof NextResponse) return auth;

    // Reconcile tasks orphaned by a server restart before listing.
    await markInterruptedServerTasks();

    const params = request.nextUrl.searchParams;
    const page = Math.max(1, Number(params.get("page")) || 1);
    const pageSize = Math.min(100, Math.max(1, Number(params.get("pageSize")) || 20));
    const userIdParam = params.get("userId");
    const where = {
      ...taskScope(auth),
      // Non-admin callers are always confined to their own tasks anyway.
      ...(auth.role === "admin" && userIdParam ? { userId: userIdParam } : {}),
    };

    const [total, tasks] = await Promise.all([
      db.uploadTask.count({ where }),
      db.uploadTask.findMany({
        where,
        orderBy: { createdAt: "desc" },
        skip: (page - 1) * pageSize,
        take: pageSize,
        include: { user: { select: { username: true } } },
      }),
    ]);
    const data = tasks.map(({ user, ...task }) => ({
      ...serializeTask(task),
      username: user?.username ?? null,
    }));
    return NextResponse.json({ success: true, data, total, page, pageSize });
  } catch (error) {
    console.error("Error listing upload tasks:", error);
    return NextResponse.json({ error: "Failed to list upload tasks" }, { status: 500 });
  }
}

// DELETE /api/upload-tasks[?userId=<id> (admin only)] - remove finished records
export async function DELETE(request: NextRequest) {
  try {
    const auth = await requireAuth(request);
    if (auth instanceof NextResponse) return auth;

    const userIdParam = request.nextUrl.searchParams.get("userId");
    const where = {
      ...taskScope(auth),
      ...(auth.role === "admin" && userIdParam ? { userId: userIdParam } : {}),
      status: { notIn: ACTIVE_STATUSES },
    };
    // Records only — uploaded dataset files are never touched.
    const result = await db.uploadTask.deleteMany({ where });
    return NextResponse.json({ success: true, deleted: result.count });
  } catch (error) {
    console.error("Error clearing upload tasks:", error);
    return NextResponse.json({ error: "Failed to clear upload tasks" }, { status: 500 });
  }
}
