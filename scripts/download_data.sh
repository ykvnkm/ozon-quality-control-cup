#!/usr/bin/env bash
# Скачать и разложить данные соревнования. Идемпотентно: докачивает, не перекачивает.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
BASE="https://storage.yandexcloud.net/ozon-ecup-2026/Quality"

mkdir -p "$RAW"

echo "==> data.csv"
curl -sSL --retry 5 --retry-delay 5 -C - -o "$RAW/data.csv" "$BASE/data.csv"

echo "==> images.zip (9.2 ГБ, долго)"
curl -L --retry 5 --retry-delay 5 -C - -o "$RAW/images.zip" "$BASE/images.zip"

echo "==> распаковка в data/raw/images/"
unzip -q -n "$RAW/images.zip" -d "$RAW"

echo "Готово:"
ls -la "$RAW"
