import glob
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- KONFIGURATION ---

# Datei-Parameter:
# None = automatisch die neueste 'simulation_log*.csv' im aktuellen Ordner laden,
# oder konkreten Dateinamen angeben, z.B. 'simulation_log_MiSpeL_monthly_25_kW_12_Mod_20261125_1520.csv'
LOG_FILE_PATH = None

# Technische Parameter (für Visualisierung von Kapazitätsgrenze & Deadband)
# Batteriekapazität wird aus '<n>_Mod' im Dateinamen und MODULE_CAPACITY_KWH berechnet
MODULE_CAPACITY_KWH = 4.864
SOC_DEADBAND_LOW = 0.12
SOC_DEADBAND_HIGH = 0.88

# Ansichts-Steuerung
# Format: 'YYYY-MM-DD' oder None (Mitte des Datensatzes)
START_DATE_STR = '2026-03-18'
VIEW_DAYS = 3         # Anzahl der Tage, die angezeigt werden sollen


def resolve_log_file(filepath):
    if filepath:
        return filepath
    candidates = glob.glob('simulation_log*.csv') + glob.glob('simulation_detailed_log*.csv')
    if not candidates:
        raise FileNotFoundError("Keine 'simulation_log*.csv' im aktuellen Ordner gefunden.")
    latest = max(candidates, key=os.path.getmtime)
    return latest


def parse_module_count(filepath):
    filename = os.path.basename(filepath)
    match = re.search(r'(?:^|_)(\d+)_Mod(?=_|\.|$)', filename)
    if not match:
        raise ValueError(
            f"Konnte Modulanzahl ('<n>_Mod') nicht aus Dateinamen '{filename}' bestimmen."
        )
    return int(match.group(1))


def load_simulation_log(filepath):
    try:
        resolved = resolve_log_file(filepath)
        print(f"Lade Log-Datei: {resolved} ...")

        # Trennzeichen & Dezimalformat automatisch erkennen (';'/',' oder ','/'.')
        with open(resolved, 'r', encoding='utf-8') as f:
            header_line = f.readline()
        if ';' in header_line:
            df = pd.read_csv(resolved, sep=';', decimal=',', index_col=0)
        else:
            df = pd.read_csv(resolved, sep=',', decimal='.', index_col=0)

        # Index zu Datetime (Europe/Berlin) konvertieren
        df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
        df = df.sort_index()

        print(f"Daten geladen: {df.index.min()} bis {df.index.max()} ({len(df)} Zeilen)")
        return df, resolved
    except Exception as e:
        print(f"Fehler beim Laden: {e}")
        return None, None


def plot_results(df, source_name="", save_path=None):
    if df is None or df.empty:
        print("Keine Daten zum Plotten.")
        return

    # Zeitfenster auswählen
    if START_DATE_STR:
        start_ts = pd.Timestamp(START_DATE_STR).tz_localize('Europe/Berlin')
    else:
        mid_idx = len(df) // 2
        start_ts = df.index[mid_idx]

    end_ts = start_ts + pd.Timedelta(days=VIEW_DAYS)
    slice_df = df.loc[start_ts:end_ts]

    if slice_df.empty:
        print(f"Warnung: Keine Daten im Zeitraum {start_ts} bis {end_ts} gefunden. Nutze erste {VIEW_DAYS} Tage.")
        slice_df = df.iloc[:min(len(df), 24 * 4 * VIEW_DAYS)]

    print(f"Plotte Zeitraum: {slice_df.index.min()} bis {slice_df.index.max()}")

    # Lokale Zeit (ohne tz-Info) für saubere Matplotlib-X-Achse in Ortszeit (Berlin)
    x_time = slice_df.index.tz_localize(None)

    # Batteriekapazität aus Dateinamen (<n>_Mod * MODULE_CAPACITY_KWH) berechnen
    n_modules = parse_module_count(source_name)
    cap_kwh = n_modules * MODULE_CAPACITY_KWH
    print(f"Batteriekapazität: {n_modules} Module × {MODULE_CAPACITY_KWH} kWh = {cap_kwh:.2f} kWh")

    # --- PLOTTING ---
    # Layout: 3 Zeilen, unterste Zeile doppelt so hoch
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(14, 16),
                           gridspec_kw={'height_ratios': [1, 1, 2]})
    if source_name:
        fig.suptitle(f"Simulationsergebnis – {os.path.basename(source_name)}", fontsize=12, y=0.995)

    # ---------------------------------------------------------
    # SUBPLOT 1: PREISE
    # ---------------------------------------------------------
    ax[0].set_title("Strompreise")
    ax[0].set_ylabel("Preis in ct/kWh")

    if 'Price_Buy_Full' in slice_df.columns:
        ax[0].plot(x_time, slice_df['Price_Buy_Full'] * 100, label='Bezugspreis Letztverbrauch', color='tab:orange', linewidth=1)
    if 'Price_Buy_Arb' in slice_df.columns:
        ax[0].plot(x_time, slice_df['Price_Buy_Arb'] * 100, label='Arbitragebezug', color='tab:blue', linewidth=1)
    if 'DayAhead_EUR_kWh' in slice_df.columns:
        ax[0].plot(x_time, slice_df['DayAhead_EUR_kWh'] * 100, label='Spotpreis', color='black', alpha=0.9, linewidth=1)
    if 'Price_Sell_PV' in slice_df.columns:
        ax[0].plot(x_time, slice_df['Price_Sell_PV'] * 100, label='PV Verkaufspreis mit Marktprämie', color='gold', alpha=0.9, linewidth=1)
    if 'Price_Sell_Arb' in slice_df.columns:
        ax[0].plot(x_time, slice_df['Price_Sell_Arb'] * 100, label='Arbitrage Verkaufspreis', color='tab:red', alpha=1, linewidth=1)

    ax[0].axhline(0, color='black', linewidth=0.6, alpha=0.5)
    ax[0].legend(loc='upper right', frameon=True)
    ax[0].grid(True, alpha=0.3)

    # ---------------------------------------------------------
    # SUBPLOT 2: SOC (State of Charge)
    # ---------------------------------------------------------
    ax[1].set_title(
        f"Speicher Füllstand (Kapazität: {cap_kwh:.2f} kWh / {n_modules} Module | Deadband: {SOC_DEADBAND_LOW*100:.0f}–{SOC_DEADBAND_HIGH*100:.0f}%)"
    )
    ax[1].set_ylabel("Energie in kWh")

    if 'Opt_SoC_End_kWh' in slice_df.columns:
        ax[1].plot(x_time, slice_df['Opt_SoC_End_kWh'], color='black', label='Total', linewidth=1)

        if all(c in slice_df.columns for c in ['Opt_SoC_End_Grid', 'Opt_SoC_End_PV']):
            ax[1].stackplot(
                x_time,
                slice_df['Opt_SoC_End_Grid'],
                slice_df['Opt_SoC_End_PV'],
                labels=['Grid-Bucket (Netz)', 'PV-Bucket (PV)'],
                colors=['grey', 'lightgreen'],
                alpha=0.6
            )

    if cap_kwh > 0:
        ax[1].axhline(y=cap_kwh * SOC_DEADBAND_LOW, color='tab:orange', linestyle=':', linewidth=1.8, label=f'Deadband ({SOC_DEADBAND_LOW*100:.0f}% / {SOC_DEADBAND_HIGH*100:.0f}%)')
        ax[1].axhline(y=cap_kwh * SOC_DEADBAND_HIGH, color='tab:orange', linestyle=':', linewidth=1.8)
        ax[1].axhline(y=cap_kwh, color='black', linestyle='-', linewidth=0.8)

    ax[1].legend(loc='upper left', frameon=True)
    ax[1].grid(True, alpha=0.3)

    # ---------------------------------------------------------
    # SUBPLOT 3: LEISTUNGSBILANZ (Kombiniert)
    # ---------------------------------------------------------
    ax[2].set_title("Leistungsbilanz (Positiv: Erzeugung/Laden | Negativ: Last/Entladen)")
    ax[2].set_ylabel("Leistung in kW")

    # A) BALKEN PLOTS (Gestapelt, im Hintergrund mit zorder=2)
    # 15 min = 1/96 Tag ≈ 0.0104 Tage
    width = 0.01

    # 1. POSITIV: LADEN (PV-Bucket + Grid-Bucket)
    if all(c in slice_df.columns for c in ['Opt_PV2Batt_kW', 'Opt_Grid2Batt_kW']):
        p2b = slice_df['Opt_PV2Batt_kW']
        g2b = slice_df['Opt_Grid2Batt_kW']

        ax[2].bar(x_time, p2b, width=width, label='Laden PV-Bucket (PV)', color='lightgreen', align='center', alpha=0.7, zorder=2)
        ax[2].bar(x_time, g2b, bottom=p2b, width=width, label='Laden Grid-Bucket (Netz)', color='tab:grey', align='center', alpha=0.7, zorder=2)

    # 2. NEGATIV: ENTLADEN & BYPASS (Gestapelt nach unten)
    g2l = -slice_df.get('Opt_Grid2Load_kW', pd.Series(0.0, index=slice_df.index))
    pv2l = -slice_df.get('Opt_PV2Load_kW', pd.Series(0.0, index=slice_df.index))
    b2l = -slice_df.get('Opt_Batt2Load_kW', pd.Series(0.0, index=slice_df.index))
    b2g_grid = -slice_df.get('Opt_Batt2Grid_Grid_kW', pd.Series(0.0, index=slice_df.index))
    b2g_pv = -slice_df.get('Opt_Batt2Grid_PV_kW', pd.Series(0.0, index=slice_df.index))
    pv2g = -slice_df.get('Opt_PV2Grid_kW', pd.Series(0.0, index=slice_df.index))

    ax[2].bar(x_time, g2l, width=width, label='Lastdeckung (Netz)', color='tab:orange', align='center', alpha=0.7, zorder=2)
    ax[2].bar(x_time, pv2l, bottom=g2l, width=width, label='Lastdeckung (PV)', color='gold', align='center', alpha=0.7, zorder=2)
    ax[2].bar(x_time, b2l, bottom=g2l + pv2l, width=width, label='Lastdeckung (Batterie PV + Grid)', color='tab:green', align='center', alpha=0.7, zorder=2)
    ax[2].bar(x_time, b2g_grid, bottom=g2l + pv2l + b2l, width=width, label='Entladen Grid-Bucket (Arbitrage)', color='tab:blue', align='center', alpha=0.7, zorder=2)
    ax[2].bar(x_time, b2g_pv, bottom=g2l + pv2l + b2l + b2g_grid, width=width, label='Entladen PV-Bucket (Netz)', color='lightgreen', align='center', alpha=0.7, zorder=2)

    if pv2g.sum() < 0:
        ax[2].bar(x_time, pv2g, bottom=g2l + pv2l + b2l + b2g_grid + b2g_pv, width=width, label='PV Einspeisung (Netz)', color='gold', align='center', alpha=0.7, zorder=2)

    # B) LINIEN PLOTS (im Vordergrund)
    if 'PV_kW' in slice_df.columns:
        ax[2].plot(x_time, slice_df['PV_kW'], label='PV Erzeugung', color='gold', alpha=1.0, linewidth=1.5, zorder=5)

    # Gestapelte Last-Linien (Hauslast ganz oben in deckendem Schwarz -> Rot & Türkis erscheinen nur bei WP > 0 bzw. EV > 0)
    if all(c in slice_df.columns for c in ['Household_kW', 'WP_kW', 'EV_kW']):
        hh = slice_df['Household_kW']
        hh_wp = hh + slice_df['WP_kW']
        hh_wp_ev = hh_wp + slice_df['EV_kW']

        ax[2].plot(x_time, -hh_wp_ev, label='Hauslast + WP + EV', color='darkturquoise', alpha=1.0, linewidth=1.3, zorder=4)
        ax[2].plot(x_time, -hh_wp, label='Hauslast + Wärmepumpe', color='tab:red', alpha=1.0, linewidth=1.3, zorder=5)
        ax[2].plot(x_time, -hh, label='Hauslast', color='black', alpha=1.0, linewidth=1.4, zorder=6)
    elif 'Load_kW' in slice_df.columns:
        ax[2].plot(x_time, -slice_df['Load_kW'], label='Gesamtlast', color='black', alpha=1.0, linewidth=1.3, zorder=6)

    # Nulllinie
    ax[2].axhline(0, color='black', linewidth=1, zorder=3)

    # Schöne Datumsformatierung auf X-Achse
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.\n%H:%M'))
    ax[2].legend(loc='lower left', ncol=2, fontsize='small', frameon=True)
    ax[2].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.988])
    if save_path:
        plt.savefig(save_path, dpi=140)
        plt.close(fig)
        print(f"Plot gespeichert in: {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    df_log, resolved_path = load_simulation_log(LOG_FILE_PATH)
    if df_log is not None:
        plot_results(df_log, source_name=resolved_path)
