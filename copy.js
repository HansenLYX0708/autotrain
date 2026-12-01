import { cp } from "fs/promises";

await cp(".next/static", ".next/standalone/.next/static", {
  recursive: true,
});

await cp("public", ".next/standalone/public", {
  recursive: true,
});

await cp("tools/checkpoint_analysis.py", ".next/standalone/tools/checkpoint_analysis.py");