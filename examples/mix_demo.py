"""Run the entire mixer with generated data. No training cluster or remote downloads."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CK = HERE / "corpus-kit" if (HERE / "corpus-kit").exists() else ROOT / "scripts/corpus-kit"
DRIVER = CK.parent / "python/pt_tokenize.py" if CK.parent == HERE else ROOT / "python/pt_tokenize.py"
WORKER = CK.parent / "pt-tok" if CK.parent == HERE else ROOT / "pt-tok/target/release/pt-tok"


def mix(*args):
    subprocess.run([CK, "mix", *args], check=True, env=dict(os.environ, PYTHON=sys.executable))


def main(root):
    root.mkdir(parents=True)
    os.chdir(root)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "<eod>": 1, "science": 2, "algebra": 3},
                                           unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save("toy.json")
    Path("labels.txt").write_text(("__label__good science algebra learn explain theorem\n"
                                   "__label__bad spam buy click now\n") * 100)
    mix("train", "--input", "labels.txt", "--out", "classifier")
    cfg = dict(target_tokens=256, seq_length=16, global_batch_size=4, mode="auto",
               seed=42, alpha=0.5, sources={})
    for name, n in [("science", 40), ("algebra", 12)]:
        raw = Path(name) / "raw"
        raw.mkdir(parents=True)
        texts = [f"{name} learn explain theorem {i}\nThis is a repeated website footer." for i in range(n)]
        texts.append("spam buy click now")
        pq.write_table(pa.table({"id": [f"{name}-{i}" for i in range(n+1)], "text": texts}), raw/"part.parquet")
        attrs, output = f"{name}/attrs", f"{name}/clean"
        mix("annotate", "--input", raw, "--out", attrs, "--min-chars", "30",
            "--span-words", "6", "--model", "classifier/model.bin")
        mix("build", "--input", raw, "--attributes", attrs, "--out", output,
            "--paragraph", "remove", "--span", "tag", "--min-quality", "0.5")
        tokens = f"{name}/tokens"
        subprocess.run([sys.executable, DRIVER, "--src", output+"/data", "--out", tokens,
                        "--tokenizer", "toy.json", "--eod", "<eod>", "--procs", "2", "--engine", "rust",
                        "--pt-tok", os.getenv("PT_TOK_BIN", str(WORKER))], check=True)
        cfg["sources"][name] = dict(tokens=tokens, max_epochs=1, quality_report=output+"/mix.json")
    Path("blend.yaml").write_text(yaml.safe_dump(cfg))
    plan = "plan/training-plan.json"
    mix("plan", "--config", "blend.yaml", "--out", "plan")
    mix("validate", "--config", "blend.yaml", "--plan", plan)
    mix("render", "--plan", plan, "--out", "job", "--nodes", "2", "--gpus", "4", "--",
        "echo", "TRAINING PREVIEW")
    subprocess.run(["bash", "-n", "job/job.sbatch"], check=True)
    subprocess.run(["bash", "job/launch.sh"], check=True)
    result = json.loads(Path(plan).read_text())
    assert result["train_iters"] == 4
    assert sum(s["planned_tokens"] for s in result["sources"].values()) == 256
    print(f"Inspect {Path.cwd()}/job. No jobs submitted.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
