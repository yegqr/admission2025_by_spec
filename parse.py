# -*- coding: utf-8 -*-
"""
Парсер тексту E-DB (вступ 2025) -> CSV за спеціальністю та регіоном.

1) Шукає блоки: "Заяви вступників ... за регіонами (КОД) СПЕЦІАЛЬНІСТЬ".
2) Зчитує рядки: "Регіон \t Усього заяв \t Заяв на бюджет \t Середній конкурсний бал".
   - Коректно парсить "10 182" → 10182, кома/крапка в десяткових.
3) Агрегує дублікати (КОД, СПЕЦІАЛЬНІСТЬ, Регіон):
   - сума заяв,
   - сума заяв на бюджет,
   - середньозважений бал за "Усього заяв".
4) Додає "Рік=2025", "Освітній рівень=Бакалавр", "ГАЛУЗЬ" = перша літера коду.

Використання:
    python parse_2025_to_csv.py 2025.txt out.csv
(без аргументів: читає "2025.txt", пише "admission_2025_regions.csv")
"""

import sys
import re
import math
from pathlib import Path
import pandas as pd

HEADER_RX = re.compile(
    r'Заяви вступників, допущені до конкурсу,\s*за регіонами\s*\n\(([A-Z]\d{1,2})\)\s*([^\n]+)',
    flags=re.MULTILINE
)
ROW_RX = re.compile(
    r'^\s*([^\t\n]+)\t([\d\s]+)\t([\d\s]+)\t([\d\s.,]+)\s*$',
    flags=re.MULTILINE
)

def _to_int(s: str):
    if s is None:
        return None
    s = s.replace('\xa0', ' ').replace(' ', '')
    digits = ''.join(ch for ch in s if ch.isdigit() or ch == '-')
    return int(digits) if digits not in ('', '-') else None

def _to_float(s: str):
    if s is None:
        return None
    s = s.replace('\xa0', ' ').replace(' ', '').replace(',', '.')
    clean = ''.join(ch for ch in s if ch.isdigit() or ch in '.-')
    try:
        return float(clean) if clean not in ('', '-', '.') else None
    except ValueError:
        return None

def _parse_sections(txt: str):
    hits = list(HEADER_RX.finditer(txt))
    sections = []
    for i, m in enumerate(hits):
        code = m.group(1).strip()
        spec = m.group(2).strip()
        start = m.end()
        end = hits[i+1].start() if i + 1 < len(hits) else len(txt)
        sections.append((code, spec, txt[start:end]))
    return sections

def _parse_rows(section_text: str):
    rows = []
    for m in ROW_RX.finditer(section_text):
        region = m.group(1).strip()
        total  = _to_int(m.group(2))
        budget = _to_int(m.group(3))
        avg    = _to_float(m.group(4))
        if region and total is not None and budget is not None and avg is not None:
            rows.append((region, total, budget, avg))
    return rows

def parse_text_to_df(txt: str, add_field_galuz: bool = True):
    sections = _parse_sections(txt)
    if not sections:
        raise RuntimeError("Не знайдено жодної секції з таблицею. Перевірте формат вхідного файлу.")

    raw = []
    for code, spec, sec in sections:
        for (region, total, budget, avg) in _parse_rows(sec):
            raw.append({
                "КОД": code,
                "СПЕЦІАЛЬНІСТЬ": spec,
                "Регіон": region,
                "Усього заяв (row)": total,
                "Заяв на бюджет (row)": budget,
                "Середній конкурсний бал (row)": avg,
            })
    if not raw:
        raise RuntimeError("Не вдалося зчитати жодного рядка з даними. Можливо, змінився формат сторінки.")

    df_raw = pd.DataFrame(raw)

    def _weighted_mean(group: pd.DataFrame) -> float:
        w = group["Усього заяв (row)"].sum()
        return (group["Середній конкурсний бал (row)"] * group["Усього заяв (row)"]).sum() / w if w else math.nan

    agg = (
        df_raw
        .groupby(["КОД", "СПЕЦІАЛЬНІСТЬ", "Регіон"], as_index=False)
        .agg(**{
            "Усього заяв": ("Усього заяв (row)", "sum"),
            "Заяв на бюджет": ("Заяв на бюджет (row)", "sum"),
        })
    )
    wm = (
        df_raw
        .groupby(["КОД", "СПЕЦІАЛЬНІСТЬ", "Регіон"])
        .apply(_weighted_mean)
        .reset_index(name="Середній конкурсний бал")
    )

    out = agg.merge(wm, on=["КОД", "СПЕЦІАЛЬНІСТЬ", "Регіон"], how="left")
    out.insert(0, "Рік", 2025)
    out.insert(1, "Освітній рівень", "Бакалавр")
    if add_field_galuz:
        out.insert(2, "ГАЛУЗЬ", out["КОД"].str[0])

    out["Середній конкурсний бал"] = out["Середній конкурсний бал"].round(1)
    out = out.sort_values(["КОД", "СПЕЦІАЛЬНІСТЬ", "Регіон"]).reset_index(drop=True)
    return out, df_raw

def main():
    in_path  = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path("2025.txt")
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path("admission_2025_regions.csv")

    txt = Path(in_path).read_text(encoding="utf-8")
    final_df, raw_df = parse_text_to_df(txt)

    final_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    raw_df.to_csv(out_path.with_name(out_path.stem + "_raw_rows.csv"), index=False, encoding="utf-8-sig")

    n_sections = final_df[["КОД", "СПЕЦІАЛЬНІСТЬ"]].drop_duplicates().shape[0]
    n_rows     = final_df.shape[0]
    dup_info   = raw_df.groupby(["КОД", "СПЕЦІАЛЬНІСТЬ", "Регіон"]).size().reset_index(name="кількість_входжень")
    many       = dup_info[dup_info["кількість_входжень"] > 1].shape[0]

    print(f"OK. Розпізнано секцій: {n_sections}. Рядків у фінальному CSV: {n_rows}.")
    print(f"Були дублікатні пари (код+спец+регіон): {many}.")
    print(f"Записано:\n - {out_path.resolve()}\n - {out_path.with_name(out_path.stem + '_raw_rows.csv').resolve()}")

if __name__ == "__main__":
    main()
