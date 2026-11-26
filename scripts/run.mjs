import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(__dirname, "..");

function candidatePythons() {
  const candidates = [];
  if (process.env.PYTHON) {
    candidates.push(process.env.PYTHON);
  }

  const venvCandidates = [
    path.join(projectRoot, ".venv", "Scripts", "python.exe"),
    path.join(projectRoot, ".venv", "bin", "python"),
    path.join(projectRoot, "venv", "Scripts", "python.exe"),
    path.join(projectRoot, "venv", "bin", "python"),
  ];
  for (const p of venvCandidates) {
    if (fs.existsSync(p)) candidates.push(p);
  }

  if (process.platform === "win32") {
    const localAppData = process.env.LOCALAPPDATA;
    if (localAppData) {
      const pyBin = path.join(localAppData, "Python", "bin", "python.exe");
      if (fs.existsSync(pyBin)) candidates.push(pyBin);
    }

    const where = spawnSync("where.exe", ["python"], { encoding: "utf8" });
    if (where.status === 0 && where.stdout) {
      for (const line of where.stdout.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (trimmed && !trimmed.toLowerCase().includes("windowsapps")) {
          candidates.push(trimmed);
        }
      }
    }
    candidates.push("py");
  } else {
    candidates.push("python3", "python");
  }

  return [...new Set(candidates)];
}

function resolvePython() {
  for (const bin of candidatePythons()) {
    const baseArgs = bin === "py" ? ["-3"] : [];
    const probe = spawnSync(
      bin,
      [...baseArgs, "-c", "import numpy, pandas, scipy, matplotlib, pytest"],
      { stdio: "ignore" }
    );
    if (probe.status === 0) {
      return { bin, baseArgs };
    }
  }
  console.error(
    "Error: Could not find a Python 3.11+ interpreter with numpy, pandas, scipy, matplotlib, and pytest installed.\n" +
      "Install dependencies with: pip install -r requirements.txt"
  );
  process.exit(1);
}

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node scripts/run.mjs <module_args...>");
  process.exit(1);
}

const { bin, baseArgs } = resolvePython();
const res = spawnSync(bin, [...baseArgs, ...args], {
  cwd: projectRoot,
  stdio: "inherit",
});
process.exit(res.status ?? 1);
