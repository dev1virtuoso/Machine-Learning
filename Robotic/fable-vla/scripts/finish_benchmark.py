import sys, json, time
sys.path.insert(0, '.')
from pathlib import Path
from fable.config import ExperimentConfig
from fable.continual.stream import run_stream
from fable.baselines.registry import build_baseline_config
from fable.utils import resolve_device, set_seed, save_json
from fable.analysis.report import build_report

out = Path("results/benchmark")
base = ExperimentConfig.load("configs/quickstart.yaml")
base.output_dir = str(out)
base.model.pretrained = str(out / "checkpoints" / "pretrained.pt")
dev = resolve_device("auto")
set_seed(0)

rows = []
for d in sorted(out.glob("quickstart__*")):
    rp = d / "results.json"
    if not rp.exists():
        continue
    try:
        json.loads(rp.read_text())
    except Exception:
        continue
    r = json.loads(rp.read_text())
    m = r["metrics"]
    import yaml

    cfgj = yaml.safe_load((d / "config.json").read_text())
    rows.append(
        {
            "method": d.name.split("__")[1],
            "budget_frac": cfgj["scheduler"]["budget_frac"],
            **m,
            "run_dir": str(d),
            "wall_s": m.get("elapsed_s", 0),
        }
    )
print("loaded", len(rows), flush=True)

for bf in (1.0, 10.0):
    cfg = build_baseline_config("fable", base)
    cfg.scheduler.budget_frac = bf
    cfg.name = f"quickstart__budget{bf:g}"
    t = time.time()
    st = run_stream(cfg, device=dev, save=True)
    rows.append(
        {
            "method": f"fable@budget{bf:g}",
            "budget_frac": bf,
            **st.metrics,
            "run_dir": str(st.run_dir),
            "wall_s": round(time.time() - t, 1),
        }
    )
    print("done", bf, st.metrics["avg_accuracy"], st.metrics["avg_forgetting"], flush=True)

save_json(rows, out / "sweep.json")
rep = build_report(
    [Path(r["run_dir"]) for r in rows],
    out_dir="docs/figures",
    make_figures=True,
    theory_path="results/theory/theory.json",
)
print("HV", rep["hypervolume"])
print(rep["table"])
