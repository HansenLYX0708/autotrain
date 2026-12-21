/**
 * Console-log helper checks.
 *
 *   npx tsx scripts/check-console-log.ts
 *   Set AUTOTRAIN_TEST_PADDLE_PYTHON to a Paddle interpreter to also exercise
 *   the actual launcher with concurrent CPU-only workers (no training).
 *
 * Covers `src/lib/job-console.ts` (launch isolation, AMP fold, incremental summary, range
 * readers, search) and `src/lib/chart-decimate.ts` (min/max decimation) —
 * the pieces the console API route is a thin wrapper over.
 */
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { execFile } from "child_process";
import { promisify } from "util";
import {
  buildFailureMessage,
  describeNativeCrash,
  emptyAmp,
  foldAmpLine,
  paddleLaunchEnv,
  paddleLoaderFailure,
  readAmpSummary,
  readBefore,
  readFrom,
  readLastLines,
  readTail,
  runHeader,
  searchFile,
  workerExitCode,
} from "../src/lib/job-console";
import { decimateMinMax, chartXAxis } from "../src/lib/chart-decimate";

let failures = 0;
function check(name: string, ok: boolean, detail?: unknown) {
  if (ok) {
    console.log(`  PASS  ${name}`);
  } else {
    failures += 1;
    console.log(`  FAIL  ${name}`, detail ?? "");
  }
}
function eq(name: string, got: unknown, want: unknown) {
  check(name, JSON.stringify(got) === JSON.stringify(want), { got, want });
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "console-check-"));
const file = path.join(dir, "autotrain-console.log");

async function main() {
  const trace = [
    "Exception in thread Thread-5:",
    "Traceback (most recent call last):",
    '  File "D:\\env\\paddle\\io\\dataloader\\dataloader_iter.py", line 235, in _thread_loop',
    '  File "operators.py", line 1657, in random_crop',
    "TypeError: invalid argument",
  ].join("\r\n");
  check("fatal Paddle fetch traceback", paddleLoaderFailure(trace)?.includes("RandomCrop") === true);
  eq("unrelated thread", paddleLoaderFailure(trace.replace("_thread_loop", "other")), null);
  eq("caught transform error", paddleLoaderFailure(trace.slice(trace.indexOf("Traceback"))), null);
  eq("incomplete traceback", paddleLoaderFailure(trace.split("TypeError")[0]), null);
  console.log("[0] concurrent Paddle launch logs and restart isolation");
  {
    const workDir = path.join(dir, "shared framework");
    const consolePath = path.join(dir, "user with spaces", "job", "autotrain-console.log");
    const first = paddleLaunchEnv("job-a", consolePath, workDir);
    const second = paddleLaunchEnv("job-b", consolePath, workDir);
    const resumed = paddleLaunchEnv("job-a", consolePath, workDir);
    const fallback = paddleLaunchEnv("../legacy/job", null, workDir);
    const runs = [first, second, resumed, fallback];
    eq("each job/run has a unique directory", new Set(runs.map(r => r.PADDLE_LOG_DIR)).size, 4);
    eq("each job/run has a unique launch ID", new Set(runs.map(r => r.PADDLE_JOB_ID)).size, 4);
    check("logs stay beside the console", first.PADDLE_LOG_DIR.startsWith(path.dirname(consolePath) + path.sep));
    check("legacy job without output dir stays inside workDir", fallback.PADDLE_LOG_DIR.startsWith(workDir + path.sep));
    check("all log paths are absolute", runs.every(r => path.isAbsolute(r.PADDLE_LOG_DIR)));
    check("job IDs are safe segments", runs.every(r => /^[a-zA-Z0-9_-]+$/.test(r.PADDLE_JOB_ID)));
    fs.mkdirSync(workDir, { recursive: true });
    for (const run of runs) fs.mkdirSync(run.PADDLE_LOG_DIR, { recursive: true });

    // Optional real Paddle launcher smoke test, with a tiny worker and no model
    // or training. Otherwise emulate its rank-based filenames using Node.
    const python = process.env.AUTOTRAIN_TEST_PADDLE_PYTHON;
    const worker = path.join(workDir, python ? "worker.py" : "worker.cjs");
    fs.writeFileSync(worker, python ? [
      "import os, time",
      "for i in range(10):",
      "    print(os.environ['PADDLE_JOB_ID'], flush=True)",
      "    time.sleep(0.05)",
    ].join("\n") : [
      "const fs = require('fs'), path = require('path');",
      "const dir = process.env.PADDLE_LOG_DIR, id = process.env.PADDLE_JOB_ID;",
      "fs.writeFileSync(path.join(dir, 'backup_env.0.json'), JSON.stringify({PADDLE_JOB_ID: id}));",
      "let n = 0; const timer = setInterval(() => {",
      "  fs.appendFileSync(path.join(dir, 'workerlog.0'), id + '\\n');",
      "  if (++n === 10) clearInterval(timer);",
      "}, 50);",
    ].join("\n"));
    const execute = promisify(execFile);
    const launch = (run: typeof first) => execute(
      python || process.execPath,
      python ? ["-m", "paddle.distributed.launch", "--nproc_per_node", "1", worker] : [worker],
      {
        cwd: workDir,
        env: { ...process.env, CUDA_VISIBLE_DEVICES: "", PYTHONIOENCODING: "utf-8", ...run },
        timeout: 60000,
      },
    );
    await Promise.all([launch(first), launch(second)]);
    const previous = fs.readFileSync(path.join(first.PADDLE_LOG_DIR, "workerlog.0"), "utf8");
    await launch(resumed);
    eq("restart leaves original worker log intact", fs.readFileSync(path.join(first.PADDLE_LOG_DIR, "workerlog.0"), "utf8"), previous);
    for (const run of [first, second, resumed]) {
      const log = fs.readFileSync(path.join(run.PADDLE_LOG_DIR, "workerlog.0"), "utf8").trim().split(/\r?\n/);
      check(`only own worker output: ${run.PADDLE_JOB_ID}`, log.length === 10 && log.every(line => line === run.PADDLE_JOB_ID));
      const backup = JSON.parse(fs.readFileSync(path.join(run.PADDLE_LOG_DIR, "backup_env.0.json"), "utf8"));
      eq("worker environment belongs to the same run", backup.PADDLE_JOB_ID, run.PADDLE_JOB_ID);
    }
    check("no shared worker log created", !fs.existsSync(path.join(workDir, "log", "workerlog.0")));
  }

  console.log("[1] foldAmpLine");
  {
    let s = emptyAmp();
    s = foldAmpLine(s, "noise line");
    eq("non-matching line ignored", s, emptyAmp());

    s = foldAmpLine(s, "Found inf or nan, current scale is: 1024.0, decrease to: 1024.0*0.5");
    eq("first event", s, { count: 1, initialScale: 1024, currentScale: 512, minScale: 512, lastLine: "Found inf or nan, current scale is: 1024.0, decrease to: 1024.0*0.5" });

    s = foldAmpLine(s, "Found inf or nan, current scale is: 512.0, decrease to: 512.0*0.5");
    eq("second event", { ...s, lastLine: null }, { count: 2, initialScale: 1024, currentScale: 256, minScale: 256, lastLine: null });

    s = foldAmpLine(s, "Found inf or nan, current scale is: 128");
    eq("no multiplier -> ratio 0.5", { ...s, lastLine: null }, { count: 3, initialScale: 1024, currentScale: 64, minScale: 64, lastLine: null });

    const beforeReset = s;
    s = foldAmpLine(s, runHeader(new Date()).trim());
    eq("run header resets", s, emptyAmp());
    check("reset dropped previous", beforeReset.count === 3);

    s = foldAmpLine(s, "Found inf or nan, current scale is: banana");
    eq("non-finite scale ignored", s, emptyAmp());
  }

  console.log("[2] readAmpSummary incremental, split line, truncation");
  {
    fs.writeFileSync(file, runHeader(new Date("2026-10-29T00:00:00Z")));
    fs.appendFileSync(file, "Found inf or nan, current scale is: 1024.0, decrease to: 1024.0*0.5\n");
    let s = await readAmpSummary(file);
    eq("first scan", { ...s, lastLine: null }, { count: 1, initialScale: 1024, currentScale: 512, minScale: 512, lastLine: null });

    // Split the next AMP line across two appends.
    fs.appendFileSync(file, "Found inf or nan, current scale is: 512.");
    s = await readAmpSummary(file);
    eq("partial line held back", s.count, 1);
    fs.appendFileSync(file, "0, decrease to: 512.0*0.5\nunrelated\n");
    s = await readAmpSummary(file);
    eq("split line folded once complete", { ...s, lastLine: null }, { count: 2, initialScale: 1024, currentScale: 256, minScale: 256, lastLine: null });

    // Second run resets the summary.
    fs.appendFileSync(file, runHeader(new Date("2026-10-29T01:00:00Z")));
    fs.appendFileSync(file, "Found inf or nan, current scale is: 8.0, decrease to: 8.0*0.5\n");
    s = await readAmpSummary(file);
    eq("second run only", { ...s, lastLine: null }, { count: 1, initialScale: 8, currentScale: 4, minScale: 4, lastLine: null });

    // Truncation resets the scan.
    fs.writeFileSync(file, "Found inf or nan, current scale is: 2.0\n");
    s = await readAmpSummary(file);
    eq("truncated file rescanned", { ...s, lastLine: null }, { count: 1, initialScale: 2, currentScale: 1, minScale: 1, lastLine: null });
  }

  console.log("[3] range readers with multi-byte UTF-8");
  {
    // Lines mixing ASCII and multi-byte characters; byte offsets must stay exact.
    const lines = [
      "ascii line one",
      "训练已经开始，中文占三字节",
      "Found inf or nan, current scale is: 64.0",
      "short",
      "last line no newline",
    ];
    const content = lines.slice(0, 4).join("\n") + "\n" + lines[4];
    fs.writeFileSync(file, content, "utf-8");
    const totalBytes = Buffer.byteLength(content, "utf-8");

    const tail = await readTail(file, 40);
    check("tail size", tail.size === totalBytes);
    check("tail hasMore", tail.hasMore === true);
    check("tail ends at EOF", tail.end === totalBytes);
    check("tail starts on a line boundary", tail.text.split("\n")[0] === "short" || tail.text.split("\n")[0] === "last line no newline", tail.text);
    check("tail text complete", tail.text.endsWith("last line no newline"));

    const full = await readTail(file, totalBytes + 10);
    eq("tail of whole file", { ...full, size: 0 }, { size: 0, start: 0, end: totalBytes, text: content, hasMore: false });

    // readFrom from the start of the Chinese line: the boundary is a byte
    // offset, so compute it in bytes, not characters.
    const l0 = lines.slice(0, 1).join("\n") + "\n";
    const chineseStart = Buffer.byteLength(l0, "utf-8");
    const r1 = await readFrom(file, chineseStart, 1024, false);
    check(
      "readFrom stops before unterminated EOF line",
      r1.end === totalBytes - Buffer.byteLength(lines[4], "utf-8"),
      r1.end,
    );
    check("readFrom drops unterminated last line", r1.text === lines[1] + "\n" + lines[2] + "\n" + lines[3] + "\n", r1.text);
    check("readFrom hasMore at EOF-partial", r1.hasMore === true);

    const r2 = await readFrom(file, chineseStart, 1024, true);
    check("includePartial keeps EOF partial", r2.text === lines[1] + "\n" + lines[2] + "\n" + lines[3] + "\n" + lines[4]);
    check("includePartial end = EOF", r2.end === totalBytes);
    check("includePartial no hasMore", r2.hasMore === false);

    // Bounded read: end must be a byte count at a newline boundary.
    const r3 = await readFrom(file, 0, 30, true);
    check("bounded readFrom hasMore", r3.hasMore === true);
    check("bounded end at newline", r3.end === l0.length || r3.end === 0, r3.end);
    check("bounded text is whole lines", r3.text === "" || r3.text.endsWith("\n"));

    // readBefore ending right after line 3.
    const beforeAt = Buffer.byteLength(lines.slice(0, 3).join("\n") + "\n", "utf-8");
    const rb = await readBefore(file, beforeAt, 60);
    check("readBefore ends at before", rb.end === beforeAt);
    check("readBefore line boundary", rb.text.endsWith("\n") && !rb.text.startsWith("ascii"), rb.text);
    check("readBefore hasMore", rb.hasMore === (rb.start > 0));
    const rbAll = await readBefore(file, beforeAt, beforeAt + 100);
    check("readBefore whole head", rbAll.text === lines.slice(0, 3).join("\n") + "\n");
    check("readBefore start 0 -> no hasMore", rbAll.start === 0 && rbAll.hasMore === false);
  }

  console.log("[4] searchFile");
  {
    const res = await searchFile(file, "found inf");
    check("search case-insensitive", res.totalMatches === 1);
    check("match line number", res.matches[0]?.line === 3, res.matches);
    check("not truncated", res.truncated === false);
    const capped = await searchFile(file, "l", 2);
    check("cap respected", capped.matches.length <= 2 && capped.truncated === (capped.totalMatches > 2));
    const none = await searchFile(file, "does-not-exist");
    check("no matches", none.totalMatches === 0 && none.matches.length === 0 && none.truncated === false);
  }

  console.log("[5] decimateMinMax");
  {
    const small = [1, 2, 3].map((v) => ({ v }));
    check("no-op under cap", decimateMinMax(small, (r) => r.v, 10) === small);

    // One spike among 10000 flat rows must survive.
    const flat = Array.from({ length: 10000 }, () => ({ v: 1 }));
    flat[4321] = { v: 999 };
    const out = decimateMinMax(flat, (r) => r.v, 4000);
    check("bounded length", out.length <= 4000 + 2, out.length);
    check("first kept", out[0] === flat[0]);
    check("last kept", out[out.length - 1] === flat[flat.length - 1]);
    check("spike kept", out.some((r) => r.v === 999));
    check("order preserved", out.every((r, i) => i === 0 || flat.indexOf(r) > flat.indexOf(out[i - 1])));

    // Nulls do not poison min/max.
    const withNulls = Array.from({ length: 5000 }, (_, i) => ({ v: i % 7 === 0 ? null : i }));
    const out2 = decimateMinMax(withNulls, (r) => r.v, 100);
    check("nulls tolerated", out2.length <= 102 && out2[0] === withNulls[0]);
  }

  console.log("[5b] chartXAxis");
  {
    const seg = Array.from({ length: 5 }, (_, i) => ({ epoch: i + 1, iteration: (i + 1) * 100, totalIter: 160000 }));
    const segAxis = chartXAxis(seg);
    check("monotonic iterations -> iter", segAxis.unit === "iter" && segAxis.x(seg[2], 2) === 300);

    // TorchOBB-style: epoch 1..200, iteration resets 1..74 per epoch.
    const obb = Array.from({ length: 200 * 74 }, (_, i) => ({ epoch: Math.floor(i / 74) + 1, iteration: (i % 74) + 1, totalIter: 74 }));
    const obbAxis = chartXAxis(obb);
    check("resetting 1-based -> epoch unit", obbAxis.unit === "epoch");
    check(
      "epoch1/iter1 ~= 1/74",
      Math.abs(obbAxis.x(obb[0], 0) - 1 / 74) < 1e-9,
      obbAxis.x(obb[0], 0),
    );
    check("last row of epoch 200 = 200", Math.abs(obbAxis.x(obb[obb.length - 1], 0) - 200) < 1e-9);

    const paddle = Array.from({ length: 3 * 10 }, (_, i) => ({ epoch: Math.floor(i / 10), iteration: (i % 10) + 1, totalIter: 10 }));
    const paddleAxis = chartXAxis(paddle);
    check("0-based epochs stay 0-based", paddleAxis.unit === "epoch" && paddleAxis.x(paddle[0], 0) === 0.1 && Math.abs(paddleAxis.x(paddle[paddle.length - 1], 0) - 3) < 1e-9);

    const noTotal = [
      { epoch: 1, iteration: 1, totalIter: 0 },
      { epoch: 1, iteration: 2, totalIter: 0 },
      { epoch: 2, iteration: 1, totalIter: 0 },
    ];
    const noTotalAxis = chartXAxis(noTotal);
    check("missing totalIter -> point", noTotalAxis.unit === "point" && noTotalAxis.x(noTotal[2], 2) === 2);
  }

  console.log("[6] failure-message helpers");
  {
    check("unsigned 0xC0000005 named", describeNativeCrash(3221225477)?.includes("0xC0000005") === true);
    check("signed 0xC0000005 named", describeNativeCrash(-1073741819)?.includes("0xC0000005") === true);
    eq("ordinary code not a crash", describeNativeCrash(1), null);
    eq("zero not a crash", describeNativeCrash(0), null);
    eq("null not a crash", describeNativeCrash(null), null);

    const launcherStderr = [
      "LAUNCH INFO 2026-08-01 10:00:00,000 Pod failed",
      "Container rank 0 status failed cmd ['D:\\\\pythonEnvs\\\\PaDet\\\\Scripts\\\\python.exe', '-u', 'tools/train.py'] code 3221225477 log H:\\\\out\\\\paddle-launch\\\\run1\\\\workerlog.0 \r\nenv {'A': 'B'}",
    ].join("\n");
    eq("worker code parsed from launcher line", workerExitCode(launcherStderr), 3221225477);
    eq("no launcher line -> null", workerExitCode("random text"), null);

    const withTail = buildFailureMessage({
      code: 4294967295,
      stderrSummary: launcherStderr,
      workerLogPath: "X\\workerlog.0",
      workerLogTail: "line a\nline b",
    });
    check("crash header", withTail.startsWith("训练进程原生崩溃"));
    check("crash names the code", withTail.includes("0xC0000005"));
    check("worker log tail labelled", withTail.includes("workerlog.0 最后 2 行"));
    check("worker log tail included", withTail.includes("line b"));
    check("launcher noise dropped", !withTail.includes("LAUNCH INFO") && !withTail.includes("env {"));

    const torch = buildFailureMessage({
      code: 1,
      stderrSummary: "Traceback...\nValueError: x",
      workerLogPath: null,
      workerLogTail: null,
    });
    check("torch keeps old format", torch.startsWith("Training failed with exit code 1:"));
    check("torch keeps stderr", torch.includes("ValueError: x"));

    const directCrash = buildFailureMessage({
      code: 3221225477,
      stderrSummary: "",
      workerLogPath: null,
      workerLogTail: null,
    });
    check("direct native crash detected", directCrash.startsWith("训练进程原生崩溃"));

    const many = path.join(dir, "many-lines.log");
    const lines = Array.from({ length: 30 }, (_, i) => `line ${i + 1}`);
    lines[15] = "x".repeat(2000);
    fs.writeFileSync(many, lines.join("\n") + "\n\n\n");
    const tail20 = await readLastLines(many, 20);
    eq("last 20 lines kept", tail20?.split("\n").length, 20);
    check("starts at line 11", tail20?.startsWith("line 11") === true, tail20?.slice(0, 20));
    check("ends at line 30", tail20?.endsWith("line 30") === true);
    check("long line truncated", tail20?.split("\n").every((l) => l.length <= 501) === true);
    eq("missing file -> null", await readLastLines(path.join(dir, "nope.log")), null);
  }

  fs.rmSync(dir, { recursive: true, force: true });
  if (failures > 0) {
    console.log(`\n${failures} FAILURE(S)`);
    process.exit(1);
  }
  console.log("\nALL PASS");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
