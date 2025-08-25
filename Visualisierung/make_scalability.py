# make_scalability.py

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SZENARIEN_DATEIEN: Dict[str, str] = {
    "Kleines Szenario": "results_small.csv",
    "Mittleres Szenario": "results_medium.csv",
    "Großes Szenario": "results_large.csv",
}
OUTPUT_DIR = Path("results_png")
DPI = 200  # Auflösung


def _load_and_combine() -> pd.DataFrame:
    """Lädt alle Szenario-CSV-Dateien, fügt eine 'szenario'-Spalte hinzu und kombiniert sie."""
    all_dfs: List[pd.DataFrame] = []
    for szenario, datei in SZENARIEN_DATEIEN.items():
        if not Path(datei).exists():
            print(f"Warnung: Datei '{datei}' für '{szenario}' nicht gefunden – überspringe…")
            continue
        df = pd.read_csv(datei)
        df["szenario"] = szenario
        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError(
            "Keine Ergebnisdateien gefunden. Erwartet werden: "
            + ", ".join(SZENARIEN_DATEIEN.values())
        )

    combined = pd.concat(all_dfs, ignore_index=True)

    # Spaltenharmonisierung / -prüfung
    required_any_gap = ("gap" in combined.columns) or ("gap_pct" in combined.columns)
    required_cols = {"strategy", "runtime"}
    if not required_any_gap or not required_cols.issubset(combined.columns):
        raise ValueError(
            "Erforderliche Spalten nicht gefunden. Erwartet: 'strategy', 'runtime' und 'gap' "
            "(oder alternativ 'gap_pct'). Vorhanden: "
            + ", ".join(combined.columns.astype(str))
        )

    # Falls 'gap_pct' vorhanden ist, als 'gap' nutzen (in % belassen)
    if "gap" not in combined.columns and "gap_pct" in combined.columns:
        combined = combined.rename(columns={"gap_pct": "gap"})

    # Numerik erzwingen
    for col in ["runtime", "gap"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")

    # Ungültige Zeilen entfernen
    before = len(combined)
    combined = combined.dropna(subset=["strategy", "runtime", "gap"])
    combined = combined[combined["runtime"] >= 0]
    after = len(combined)
    if after < before:
        print(f"Info: {before - after} ungültige Zeilen gefiltert (NaN/negativ).")

    return combined


def _make_summary_tables(combined: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    grouped = combined.groupby(["strategy", "szenario"]).agg(
        runtime_mean=("runtime", "mean"),
        runtime_std=("runtime", "std"),
        gap_mean=("gap", "mean"),
        gap_std=("gap", "std"),
    )

    # Strategie als Index, Szenarien in Spalten, jeweils runtime/gap
    pivot_mean = pd.concat(
        {
            "runtime": grouped["runtime_mean"].unstack("szenario"),
            "gap": grouped["gap_mean"].unstack("szenario"),
        },
        axis=1,
    ).sort_index(axis=1, level=0)

    pivot_std = pd.concat(
        {
            "runtime": grouped["runtime_std"].unstack("szenario"),
            "gap": grouped["gap_std"].unstack("szenario"),
        },
        axis=1,
    ).sort_index(axis=1, level=0)

    # Runden
    pivot_mean = pivot_mean.round(2)
    pivot_std = pivot_std.round(2)
    return pivot_mean, pivot_std


def _export_table_png(df: pd.DataFrame, out_path: Path, title: str = "") -> None:
    # Schöne Spaltenüberschriften: MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [f"{top} | {sub}" for top, sub in df.columns]

    # dataframe_image versuchen
    try:
        import dataframe_image as dfi

        styled = (
            df.style.set_caption(title)
            .format(lambda v: f"{v:,.2f}")
            .set_table_styles(
                [
                    {"selector": "caption", "props": [("font-size", "14px"), ("font-weight", "bold")]},
                    {"selector": "th", "props": [("text-align", "center")]},
                ]
            )
            .hide(axis="index", subset=[])
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dfi.export(styled, str(out_path), dpi=DPI)
        print(f"[OK] Tabelle exportiert: {out_path}")
        return
    except Exception as e:
        print(f"Hinweis: dataframe_image nicht verfügbar oder Fehler ({e}). Verwende Matplotlib-Fallback…")

    # Fallback via Matplotlib
    fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 1.2), max(3, len(df) * 0.5)))
    ax.axis("off")
    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        rowLabels=df.index,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    if title:
        plt.title(title, pad=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Tabelle exportiert (Fallback): {out_path}")


def _autolabel_bars(ax):
    """Werte oberhalb der Balken anzeigen."""
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=2)


def _plot_grouped_bars(
    combined: pd.DataFrame,
    metric: str,
    ylabel: str,
    outfile: Path,
) -> None:

    # Aggregation: Mittelwerte je Szenario×Strategie
    df_plot = (
        combined.groupby(["szenario", "strategy"])[metric]
        .mean()
        .unstack("strategy")
    )

    # Reihenfolge der Szenarien konsistent halten, falls vorhanden
    scenario_order = ["Kleines Szenario", "Mittleres Szenario", "Großes Szenario"]
    df_plot = df_plot.reindex([s for s in scenario_order if s in df_plot.index])

    # Fallback: falls oben nichts gegriffen hat (z.B. andere Namen)
    if df_plot.index.isnull().any() or df_plot.index.empty:
        df_plot = df_plot.sort_index()

    # Spalten (Strategien) alphabetisch für stabile Reihenfolge
    df_plot = df_plot.reindex(sorted(df_plot.columns), axis=1)

    scenarios = list(df_plot.index)
    strategies = list(df_plot.columns)
    n_groups = len(scenarios)
    n_series = max(1, len(strategies))

    if n_groups == 0 or n_series == 0:
        print("Hinweis: Keine Daten für den Plot vorhanden.")
        return

    x = np.arange(n_groups)

    total_allowed = 0.85
    bar_width = min(total_allowed / n_series, 0.18)

    total_width = bar_width * n_series
    # gleichmäßige Offsets um die Gruppenmitte
    offsets = np.linspace(
        -total_width / 2 + bar_width / 2, total_width / 2 - bar_width / 2, n_series
    )

    # Figure-Größe dynamisch: Anzahl Gruppen und Serien berücksichtigen
    # Basisbreite + Anteil pro (Gruppe×Serie)
    fig_w = max(9.0, 1.4 * n_groups + 0.35 * n_groups * min(n_series, 8))
    fig_h = 5.2 if n_series <= 6 else 5.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Balken zeichnen
    max_val = 0.0
    for i, strat in enumerate(strategies):
        vals = df_plot[strat].values
        max_val = max(max_val, np.nanmax(vals) if len(vals) else 0.0)
        ax.bar(x + offsets[i], vals, width=bar_width, label=strat)

    # Headroom, Gitter, Labels
    if np.isfinite(max_val):
        ax.set_ylim(0, max_val * 1.15 if max_val > 0 else 1.0)
    ax.set_xlabel("Szenario")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Szenario-Vergleich nach Strategie – {metric}")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=0, ha="center")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.margins(x=0.02)

    # Legende kompakt anordnen
    ncols = 1 if n_series <= 6 else (2 if n_series <= 12 else 3)
    ax.legend(ncol=ncols, fontsize=8, handlelength=1, columnspacing=0.8)

    # Werte nur annotieren, wenn es nicht zu viele Balken sind (sonst Überlagerung)
    total_bars = n_groups * n_series
    if total_bars <= 50:
        for i, strat in enumerate(strategies):
            vals = df_plot[strat].values
            for xi, yi in zip(x + offsets[i], vals):
                if np.isfinite(yi):
                    ax.text(
                        xi, yi, f"{yi:.2f}",
                        ha="center", va="bottom", fontsize=8
                    )

    plt.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outfile, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Diagramm exportiert: {outfile}")

def main() -> None:
    print("=" * 80)
    print("                 SKALIERBARKEITSANALYSE – PNG-EXPORT")
    print("=" * 80)

    combined = _load_and_combine()
    print(f"Geladene Zeilen: {len(combined)} | Strategien: {combined['strategy'].nunique()}")

    pivot_mean, pivot_std = _make_summary_tables(combined)

    # Pivot als PNG exportieren (nur Means, Std optional separat speichern)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _export_table_png(
        pivot_mean,
        OUTPUT_DIR / "pivot_skalierbarkeit.png",
        title="Durchschnittswerte je Strategie und Szenario (runtime, gap)",
    )

    # Diagramme: runtime (Sekunden), gap (Prozent)
    _plot_grouped_bars(
        combined, metric="runtime", ylabel="Laufzeit [s]", outfile=OUTPUT_DIR / "bar_runtime.png"
    )
    _plot_grouped_bars(
        combined, metric="gap", ylabel="Gap [%]", outfile=OUTPUT_DIR / "bar_gap.png"
    )

    print("\nAlle PNGs wurden im Ordner 'results_png' gespeichert.")
    print("=" * 80)


if __name__ == "__main__":
    main()