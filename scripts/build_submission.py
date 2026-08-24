"""Сборка архива решения + локальный прогон, имитирующий проверяющую систему.

  python scripts/build_submission.py v1_text

Что делает:
  1. копирует нужные модули src/ рядом с run.py (чтобы архив был самодостаточным);
  2. гоняет run.py на срезе train, разложенном как test.csv + images/;
  3. валидирует выходной файл по правилам Result-стадии;
  4. пакует zip и печатает его размер.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_train  # noqa: E402
from src.metric import format_score, score, validate_submission  # noqa: E402

# Модули, которые нужны решению на инференсе
SRC_MODULES = ["__init__.py", "featurizer.py", "rules.py", "model_v1.py",
               "model_v2.py", "model_v3.py", "model_v4.py", "llm_rules.py"]


def stage(sub_dir: Path) -> Path:
    src_dst = sub_dir / "src"
    src_dst.mkdir(exist_ok=True)
    for mod in SRC_MODULES:
        shutil.copy2(ROOT / "src" / mod, src_dst / mod)
    return src_dst


def smoke_test(sub_dir: Path, n: int = 800) -> None:
    """Прогон как у организаторов: отдельный csv, images/ рядом, только --i/--o."""
    tmp = ROOT / "data" / "interim" / "smoke"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images").mkdir(parents=True)

    df = load_train()
    sample = df.sample(n, random_state=0).reset_index(drop=True)
    truth = sample[["id", "category", "label"]].copy()
    # В тестовых данных метки нет — воспроизводим это
    sample.drop(columns=["label"]).to_csv(tmp / "test.csv", index=False)

    out_path = tmp / "submit.csv"
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-u", "run.py", "-i", str(tmp / "test.csv"), "-o", str(out_path)],
        cwd=sub_dir, capture_output=True, text=True,
    )
    dt = time.time() - t0
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr.strip())
        raise SystemExit(f"run.py упал с кодом {proc.returncode}")

    sub = pd.read_csv(out_path)
    validate_submission(sub, expected_ids=sample["id"])
    print(f"  формат сабмита валиден, {len(sub)} строк, {dt:.1f} c на {n} товаров")
    print(f"  экстраполяция на private (3800 товаров): ~{dt / n * 3800:.0f} c при лимите 2400 c")

    from src.metric import parse_result
    pred = [parse_result(r)[1] for r in sub["result"]]
    merged = truth.merge(sub, on="id").assign(pred=pred)
    print("  метрика на этом срезе (данные видены при обучении, цифра завышена):")
    print(format_score(score(merged.label, merged.pred, merged.category)))

    lens = [len(parse_result(r)[0]) for r in sub["result"]]
    print(f"  длины комментариев: min={min(lens)}, max={max(lens)}")
    print("  пример:", sub["result"].iloc[0][:200])


def pack(sub_dir: Path) -> Path:
    zip_path = sub_dir.parent / f"{sub_dir.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(sub_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zf.write(path, path.relative_to(sub_dir))
    return zip_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="имя папки в submissions/, например v1_text")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--n", type=int, default=800, help="товаров в прогоне-имитации")
    args = ap.parse_args()

    sub_dir = ROOT / "submissions" / args.name
    if not sub_dir.is_dir():
        raise SystemExit(f"Нет такой папки: {sub_dir}")

    print(f"=== Сборка {args.name} ===")
    stage(sub_dir)
    print("  модули src/ скопированы:", ", ".join(SRC_MODULES))

    if not args.skip_test:
        smoke_test(sub_dir, n=args.n)

    zip_path = pack(sub_dir)
    size_mb = zip_path.stat().st_size / 1e6
    print(f"\nАрхив: {zip_path} ({size_mb:.1f} МБ, лимит 5000 МБ)")
    with zipfile.ZipFile(zip_path) as zf:
        print("Содержимое:")
        for info in zf.infolist():
            print(f"  {info.filename:<28s} {info.file_size / 1e6:8.2f} МБ")


if __name__ == "__main__":
    main()
