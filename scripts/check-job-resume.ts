/**
 * Resume-from-checkpoint checks.
 *
 *   npx tsx scripts/check-job-resume.ts
 *
 * Covers `src/lib/job-resume.ts` (checkpoint inventory per framework layout)
 * and the resume pieces of `src/lib/job-commands.ts` / `FRAMEWORK_META`.
 */
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { listResumeCheckpoints } from "../src/lib/job-resume";
import { buildResumeArgs, buildResumeCommand, withoutTrainingValidation } from "../src/lib/job-commands";
import { supportsResume } from "../src/lib/frameworks";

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

const root = fs.mkdtempSync(path.join(os.tmpdir(), "resume-check-"));
const touch = (p: string) => {
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, "x");
};

function main() {
  console.log("[1] PaddleDetection flat layout");
  {
    const dir = path.join(root, "pd");
    // Resumable pairs.
    for (const n of ["4", "9", "best_model", "model_final"]) {
      touch(path.join(dir, `${n}.pdparams`));
      touch(path.join(dir, `${n}.pdopt`));
    }
    // 12 has weights but no optimizer state -> silently restarts at epoch 0.
    touch(path.join(dir, "12.pdparams"));
    touch(path.join(dir, "unrelated.txt"));

    const cps = listResumeCheckpoints("PaddleDetection", dir);
    eq("names sorted step desc then named", cps.map((c) => c.name), ["9", "4", "best_model"]);
    eq("steps", cps.map((c) => c.step), [9, 4, null]);
    eq("prefix path has no extension", cps[0].path, path.join(dir, "9"));

    eq(
      "resume args",
      buildResumeArgs("PaddleDetection", cps[0].path),
      `-r "${path.join(dir, "9")}"`,
    );
    const cmd = 'python -m paddle.distributed.launch --gpus 0 tools/train.py -c "cfg.yml" --eval';
    eq(
      "resume command",
      buildResumeCommand("PaddleDetection", cmd, cps[0].path),
      `${cmd} -r "${path.join(dir, "9")}"`,
    );
  }

  for (const framework of ["PaddleDetection", "PaddleSeg", "TorchDet", "TorchSeg"]) {
    const detection = framework === "PaddleDetection";
    const config = `python tools/train.py ${detection ? "-c" : "--config"} "data --eval test/config.yml"`;
    const checkpoint = "out --do_eval test/9";
    const command = buildResumeCommand(framework, `${config} ${detection ? "--eval" : "--do_eval"} --amp`, checkpoint)!;
    const expected = `${config} --amp ${detection ? "-r" : "--resume_model"} "${checkpoint}"`;
    eq(`${framework} skip validation`, withoutTrainingValidation(command), expected);
    eq(`${framework} already disabled`, withoutTrainingValidation(expected), expected);
  }

  console.log("[2] PaddleSeg iter_N dirs need model.pdparams + model.pdopt");
  {
    const dir = path.join(root, "seg");
    for (const n of ["iter_1000", "iter_2000"]) {
      touch(path.join(dir, n, "model.pdparams"));
      touch(path.join(dir, n, "model.pdopt"));
    }
    // Missing optimizer state -> excluded.
    touch(path.join(dir, "iter_3000", "model.pdparams"));
    // Non-matching dir names are ignored.
    touch(path.join(dir, "best_model", "model.pdparams"));

    const cps = listResumeCheckpoints("PaddleSeg", dir);
    eq("names", cps.map((c) => c.name), ["iter_2000", "iter_1000"]);
    eq("target is the dir", cps[0].path, path.join(dir, "iter_2000"));
    eq(
      "resume args",
      buildResumeArgs("PaddleSeg", cps[0].path),
      `--resume_model "${path.join(dir, "iter_2000")}"`,
    );
  }

  console.log("[3] TorchSeg iter_N / TorchDet epoch_N, target = model.pt");
  {
    const segDir = path.join(root, "torchseg");
    touch(path.join(segDir, "iter_500", "model.pt"));
    touch(path.join(segDir, "iter_1500", "model.pt"));
    touch(path.join(segDir, "iter_9999", "other.bin")); // no model.pt -> excluded

    const segCps = listResumeCheckpoints("TorchSeg", segDir);
    eq("TorchSeg names", segCps.map((c) => c.name), ["iter_1500", "iter_500"]);
    eq("TorchSeg target", segCps[0].path, path.join(segDir, "iter_1500", "model.pt"));

    const detDir = path.join(root, "torchdet");
    touch(path.join(detDir, "epoch_3", "model.pt"));
    touch(path.join(detDir, "epoch_10", "model.pt"));
    touch(path.join(detDir, "iter_7", "model.pt")); // wrong prefix -> excluded

    const detCps = listResumeCheckpoints("TorchDet", detDir);
    eq("TorchDet names", detCps.map((c) => c.name), ["epoch_10", "epoch_3"]);
    eq("TorchDet target", detCps[0].path, path.join(detDir, "epoch_10", "model.pt"));
    eq(
      "TorchDet args",
      buildResumeArgs("TorchDet", detCps[0].path),
      `--resume_model "${path.join(detDir, "epoch_10", "model.pt")}"`,
    );
  }

  console.log("[4] unsupported frameworks / missing dirs");
  {
    check("PaddleClas unsupported", !supportsResume("PaddleClas"));
    check("TorchAnomaly unsupported", !supportsResume("TorchAnomaly"));
    check("TorchOBB unsupported", !supportsResume("TorchOBB"));
    check("TorchPose unsupported", !supportsResume("TorchPose"));
    eq("unsupported -> []", listResumeCheckpoints("PaddleClas", root), []);
    eq("missing dir -> []", listResumeCheckpoints("PaddleDetection", path.join(root, "nope")), []);
    eq("unsupported -> null args", buildResumeArgs("TorchAnomaly", "x"), null);
    eq("unsupported -> null command", buildResumeCommand("TorchOBB", "cmd", "x"), null);
  }

  fs.rmSync(root, { recursive: true, force: true });
  if (failures > 0) {
    console.log(`\n${failures} FAILURE(S)`);
    process.exit(1);
  }
  console.log("\nALL PASS");
}

main();
