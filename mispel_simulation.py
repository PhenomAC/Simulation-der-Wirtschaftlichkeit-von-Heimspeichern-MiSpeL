# Copyright 2025 Lukas Neusius
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""
Simulation der Profitabilität eines Heimspeichers unter Berücksichtigung von:
- Dynamischen Stromtarifen (Day-Ahead)
- Variablen Netzentgelten nach § 14a EnWG (Modul 3)
- Netzentgeltbefreiung für Speicher nach § 118 Abs. 6 EnWG (MiSpeL)
- Degradation (kalendarisch) per "Badewannenkurve"

Das Modell nutzt einen MIP-Solver (Mixed Integer Programming) via CVXPY.
"""
import pandas as pd
from datetime import timedelta, datetime
import numpy as np
import cvxpy as cp
import os
import sys
import warnings

# --- KONFIGURATION & SIMULATIONSPARAMETER ---

# Dateipfade
PRICE_FILE_PATH = 'Day Ahead EPEX Okt25-Nov26.csv'
PV_DATA_FILE_PATH = 'zusammengefasste_pv_daten_komplett.csv'
LOAD_PROFILE_FILE_PATH = 'lastprofil_15min.csv'  # Optionales externes 15-min-Lastprofil (sonst synthetischer Fallback)

# Investitionskosten
INVERTER_EUR = 2800 # 900, 2800
BATTERY_BASE_EUR = 646
BATTERY_MODULE_EUR = 656
MODULES = 11
INVEST_EUR = INVERTER_EUR + BATTERY_BASE_EUR + BATTERY_MODULE_EUR * MODULES

# Technische Daten
MODULE_CAPACITY_KWH = 4.864
BATTERY_CAPACITY_KWH = MODULES * MODULE_CAPACITY_KWH #73
BATTERY_POWER_KW = 25 # 10
MAX_GRID_EXPORT_KW = 30.0        # Max. Einspeiseleistung am Netzverknüpfungspunkt Z1 (VDE-AR-N 4100, Vermeidung Wandlermessung)
MAX_GRID_IMPORT_KW = 30.0        # Max. Bezugsleistung am Netzverknüpfungspunkt Z1 (44 A Direktmessung nach VDE-AR-N 4100)

# Ausgabedateien (mit Zeitstempel YYYYMMDD_HHMM, damit frühere Läufe nicht überschrieben werden)
RUN_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M')
LOG_EXPORT_FILE = f'simulation_log_MiSpeL_monthly_{BATTERY_POWER_KW}_kW_{MODULES}_Mod_{RUN_TIMESTAMP}.csv'
SUMMARY_EXPORT_FILE = f'simulation_summary_MiSpeL_monthly_{BATTERY_POWER_KW}_kW_{MODULES}_Mod_{RUN_TIMESTAMP}.txt'

# Effizienzen (AC-GEKOPPELTES SYSTEM)
AC_EFFICIENCY = 0.951
EFF_IN = AC_EFFICIENCY
EFF_OUT = AC_EFFICIENCY

# Zeit-Parameter
TIME_STEP_HOURS = 0.25           # 15 Minuten

# --- KOSTEN STRUKTUR (§ 14a EnWG Modul 3) ---
# Definition der Preisbestandteile für die Berechnung der Rückerstattungen und Kosten

# Feste Bestandteile (ct/kWh)
LEVIES = 3.50                    # Umlagen (KWKG, Offshore, etc.) - privilegierbar nach § 21 EnFG
ELECTRICITY_TAX = 0.1           # Stromsteuer (Annahme: Absenkung ab 2027 auf 0,1 ct/kWh) - privilegierbar nach § 11a StromStV für Netzeinspeisung
CONCESSION_FEE_LOW = 0.61        # Konzessionsabgabe Niedriglast (ct/kWh) - NICHT erstattungsfähig
CONCESSION_FEE_STD = 1.32        # Konzessionsabgabe Sonst (ct/kWh) - NICHT erstattungsfähig
VAT_RATE = 0.19                  # Mehrwertsteuer (19%)

# Gebühren bei LUOX Stromtarif und Direktvermarktung
FEE_NON_REFUND = 0.42            # Herkunftsnachweise Brutto in ct/kWh (immer fällig)
FEE_BUY_RATE = 0.07              # Variables Dienstleistungsentgelt Beschaffung: 3% netto auf |Börsenwert| + Ausgleichskosten 4 % (zzgl. MwSt)
FEE_SELL_RATE = 0.03             # Variables Dienstleistungsentgelt Verkauf: 3% netto auf |Börsenwert| (ohne Marktprämie, zzgl. MwSt)

# Feste Jahresgebühren & Entlastungen MIT Speicher (alle Werte brutto inkl. 19% USt in EUR/a)
LUOX_DV_FIXED_ANNUAL_EUR = 161.70            # Feste Grundgebühr Direktvermarktung LUOX (brutto)
LUOX_TARIFF_FIXED_ANNUAL_EUR = 209.52        # Fester Grundpreis Dynamischer Stromtarif LUOX (brutto)
PAR14A_MODUL1_REDUCTION_ANNUAL_EUR = 154.88  # Pauschale Netzentgeltreduzierung § 14a EnWG Modul 1 (gilt in Modul 1 & Modul 3, brutto)
MSB_EXTRA_ANNUAL_EUR = 50.0                  # Mehrkosten Messstellenbetrieb (Speicherzähler Z2 / iMSys-Delta / Steuerbox, brutto)

# Netzentgelt-Tarifmodell (§ 14a EnWG):
# 'MODUL_1': Einheitliches Netzentgelt 24/7 (FLAT_FEE_MODUL1 = 8.39 ct/kWh netto, Konzession CONCESSION_FEE_STD)
# 'MODUL_3': Zeitvariable Netzentgelte (VAR_FEE_LOW / VAR_FEE_STD / VAR_FEE_HIGH)
GRID_FEE_TARIFF_MODE = 'MODUL_3'

# Netzentgelte (§ 14a EnWG) netto in ct/kWh
FLAT_FEE_MODUL1 = 8.39           # Modul 1: Dauerhaftes Netzentgelt (24/7)
VAR_FEE_LOW = 0.84               # Modul 3 Niedriglasttarifstufe: 00:00 - 07:00
VAR_FEE_STD = 8.39               # Modul 3 Standardlasttarifstufe: Übrige Zeit
VAR_FEE_HIGH = 13.78             # Modul 3 Hochlasttarifstufe: 15:00 - 20:00

# Referenz OHNE Speicher: Bisherige Zählerkaskade (Wärmepumpe + Hausstrom + EEG-Einspeisevergütung)
BASE_WP_IMPORT_ANNUAL_KWH = 4198.0     # kWh/a real gemessener Netzbezug Wärmepumpe (Kaskade)
BASE_HOUSE_IMPORT_ANNUAL_KWH = 1633.0  # kWh/a real gemessener Netzbezug Hausstrom (Kaskade)
BASE_WP_TARIFF_EUR = 0.2485            # EUR/kWh brutto inkl. 19% USt (fixer Wärmepumpentarif)
BASE_WP_FIXED_ANNUAL_EUR = 138.00      # EUR/a brutto inkl. 19% USt (Grundpreis Wärmepumpentarif)
BASE_HOUSE_TARIFF_EUR = 0.3300         # EUR/kWh brutto inkl. 19% USt (fixer Hausstromtarif)
BASE_HOUSE_FIXED_ANNUAL_EUR = 144.00   # EUR/a brutto inkl. 19% USt (Grundpreis Hausstromtarif)
FIXED_FEED_IN_TARIFF = 0.076           # EUR/kWh Einspeisevergütung (0% MwSt); +0.4 = 8 ct/kWh als Basis für Marktprämie bei Direkteinspeisung

# Marktprämie (Jahresmarktwert Solar)
# Referenzwert: 8.00 ct/kWh; Jahresmarktwert Solar 2025: 4.508 ct/kWh
# -> Marktprämie: 3.492 ct/kWh (konstant über das Jahr bei Abgrenzungsoption in AW>0 Zeiten)
# Wird global definiert, da für Preisvektoren UND Ex-Post-Korrektur benötigt.
# Jahresmarktwert Solar 2026 Abschätzung 6.1 ct/kWh -> Marktprämie: 1.9 ct/kWh (konservative Zukunftsabschätzung)
MARKET_PREMIUM_EUR = 0.019

# --- MISPEL REGULATORIK-PARAMETER (Beschluss 618-25-02 vom 01.10.2026, Basisfall A1) ---
# § 51 EEG / Formel (24)¼ (AW>0-Zeiten):
# False: Bestandsanlage 2023 (< 400 kW, § 51 Abs. 3 EEG 2023) -> AW > 0 auch bei negativen Spotpreisen
# True:  Neuanlage ab 25.02.2025 (Solarspitzengesetz) -> AW = 0 ab erster negativer Viertelstunde (DayAhead < 0)
APPLY_NEG_PRICE_ZERO_AW = False

# Netzentgelt-Erstattung bei zeitvariablen Netzentgelten (§ 14a Modul 3 / Modul 1 + § 118 Abs. 6 S. 3 EnWG):
# 'A9_MIN': Strenge Analogie zu MiSpeL Sonderfall A9 -> Erstattung zum niedrigsten im Monat bezogenen
#           Netzentgeltsatz (UWnM; Modul 1: 8.39 ct, Modul 3: 0.84 ct). Da dieser Satz monatskonstant ist,
#           genügt ein 2-Bucket-Modell (Grid + PV), bei dem die erwartete MiSpeL-Erstattung direkt bei
#           der Netz-Ausspeisung (batt2grid_grid) gutgeschrieben wird.
GRID_FEE_REFUND_MODE = 'A9_MIN'

# Privilegierungsfähige Stromspeicherverluste (Formel 19 -> Gesamtmenge Formel 20 statt nur Formel 16):
# Umlagen (§ 21 EnFG) nutzen stets Formel (20). Für Netzentgelte (§ 118 Abs. 6 S. 3 EnWG) und
# Stromsteuer (§ 11a Abs. 3 StromStV) verweist das Gesetz auf § 21 EnFG entsprechend:
INCLUDE_LOSSES_IN_GRID_FEE_REFUND = True
INCLUDE_LOSSES_IN_TAX_REFUND = True

# --- MISPEL KORREKTUR-PARAMETER ---
# Da der Solver die monatliche "Verdünnung" der Rückerstattung durch PV-Speicher-Eigenverbrauch
# (Formel 16 = max(0, (13) - (15))) im 34h-Horizont nicht direkt sieht, wird ein Schattenpreis
# (Penalty) auf den Arbitrage-Einkauf aufgeschlagen.
# 'MONTHLY_EMPIRICAL': Empirische Monatsfaktoren (1..12), kalibriert aus dem letzten Simulationslauf
#                      (Grenzwertbetrachtung f13 vs. f15: 0.0 im Winter bei f13 >> f15, abgestuft im Sommer)
# 'SEASONAL_AUTO':     Automatische Schätzung aus PV-Überschuss / Restlast pro Monat
# 'STATIC':            Statischer Jahreswert aus ESTIMATED_GRID_SHARE & ESTIMATED_SELF_CONS_SHARE
MISPEL_PENALTY_MODE = 'MONTHLY_EMPIRICAL'

# Empirische Monatsfaktoren [0.0 .. 1.0] (Anteil des Brutto-Risk-Spreads als Schattenpreis),
# abgeleitet aus simulation_summary_MiSpeL_monthly.txt & Log (f13 - f15 je Monat):
MONTHLY_DILUTION_FACTORS = {
     1: 0.00,  # f13-f15 = +420.5 kWh
     2: 0.00,  # f13-f15 = +209.7 kWh
     3: 0.00,  # f13-f15 = +162.2 kWh
     4: 0.75,  # f13-f15 = -140.1 kWh
     5: 0.75,  # f13-f15 = -121.8 kWh
     6: 0.30,  # f13-f15 = -32.7 kWh
     7: 0.35,  # f13-f15 = +7.3 kWh
     8: 0.30,  # f13-f15 = -29.7 kWh
     9: 0.00,  # f13-f15 = +428.6 kWh
    10: 0.00,  # f13-f15 = +544.0 kWh
    11: 0.00,  # f13-f15 = +396.7 kWh
    12: 0.00,  # f13-f15 = +385.3 kWh
}

# Aktualisierte empirische Jahreswerte aus letzter Summary (nur für MISPEL_PENALTY_MODE = 'STATIC'):
ESTIMATED_GRID_SHARE = 0.29         # Formel 9 / Formel 5 = 5465 / 18866 kWh
ESTIMATED_SELF_CONS_SHARE = 0.23    # Batt2Load / Z2V ≈ 4324 / 18866 kWh

# --- DEGRADATIONS-MODELL (Deadband) ---
SOC_DEADBAND_LOW = 0.12          # Unterhalb 12% SoC beginnt quadratische Strafe
SOC_DEADBAND_HIGH = 0.88         # Oberhalb 88% SoC beginnt quadratische Strafe
COST_SOC_QUAD = 2                # Faktor für quadratische Strafe an den Rändern
USE_MILP_PWL_DEADBAND = True     # True: Stückweise lineare Approximation (reines MILP -> HiGHS 5-15x schneller)
                                 # False: Exaktes quadratisches MIQP (SCIP)

# --- SOLVER-KONFIGURATION (HiGHS / SCIP) ---
SCIP_REL_GAP = 0.01              # 1% relativer Gap
SCIP_ABS_GAP = 0.05              # 5 Cent absoluter Gap pro 34h-Fenster (verhindert Hängen bei Kosten nahe 0 EUR)
SCIP_TIME_LIMIT = 60             # Max. 60 Sekunden pro Optimierungsfenster

# Simulation
ANNUAL_CONSUMPTION_TARGET_KWH = 9756.0
LOAD_RANDOM_SEED = 42            # Fester Seed für reproduzierbare synthetische Last (None für zufällig)
OPTIMIZATION_HORIZON_HOURS = 34
EXECUTION_HOURS = 24             
OPTIMIZATION_TRIGGER_HOUR = 14   
SIM_START_DATE = '2025-11-18'            # Optional: 'YYYY-MM-DD', z.B. '2025-05-01'
SIM_END_DATE = '2026-11-19'              # Optional: 'YYYY-MM-DD'

# --- 1. HILFSFUNKTIONEN ---

def get_efficiency_curve(soc_kwh, capacity_kwh):
    """
    Reine LFP-Zell-Effizienz (einseitig, DC-seitig, ohne Wechselrichter) in Abhängigkeit vom SoC.
    Dyness Stack100 bei geringer C-Rate (~0.1-0.4C):
    - 18-95% SoC: 98.25% einseitig (~96.5% DC-DC Round-Trip)
    - 0-18% & 95-100% SoC: Linearer Abfall auf 94.7% einseitig (~89.7% DC-DC Round-Trip)
    (Multipliziert mit WR-Spitzenwirkungsgrad 98.25% ergibt dies exakt 96.5% bzw. 93.0% gesamt.)
    """
    soc_p = (soc_kwh / capacity_kwh) * 100.0
    eff = np.full_like(soc_p, 0.9825, dtype=float)
    
    mask_low = soc_p < 18.0
    eff[mask_low] = 0.947 + (soc_p[mask_low] / 18.0) * (0.9825 - 0.947)
    
    mask_high = soc_p > 95.0
    eff[mask_high] = 0.9825 + ((soc_p[mask_high] - 95.0) / 5.0) * (0.947 - 0.9825)
    
    return eff


def get_inverter_efficiency(power_kw, rated_power_kw, direction='discharge'):
    """
    Leistungsabhängiger Wirkungsgrad des Wechselrichters laut Datenblatt
    Kostal PLENTICORE BI 25 G3 (getrennte Kennlinien AC2BAT & BAT2AC):
    - direction='charge'    (AC2BAT, grün):  Peak ~98.3%, 5%->93.8%, 20%->98.0%, 90%->97.9%
    - direction='discharge' (BAT2AC, blau):  Peak ~98.3%, 5%->93.4%, 20%->97.8%, 95%->97.8%
    - Bereich 4.8%..100% P_r: Interpolation entlang der pixelgenau digitalisierten Datenblattkurve.
    - Teillast < 4.8% P_r: Physikalisches Verlustmodell P_loss = P_0 + k1*P mit stetigem
      Anschluss an den Messpunkt bei 4.8% P_r (P_0 ~ 63 W Laden / ~68 W Entladen bei 25 kW).
    """
    p = np.asarray(power_kw, dtype=float)
    p_rel = np.clip(p / max(rated_power_kw, 1e-6), 0.0, 1.0)

    if direction == 'charge':
        # AC2BAT (grüne Datenblatt-Kurve PLENTICORE BI 25 G3, p_rel = P_BAT / P_AC,r)
        p_knots = np.array([
            0.048, 0.050, 0.075, 0.100, 0.125, 0.150, 0.175, 0.200,
            0.250, 0.300, 0.350, 0.400, 0.500, 0.600, 0.700, 0.800, 0.900, 1.000
        ])
        eta_knots = np.array([
            0.9367, 0.9376, 0.9486, 0.9588, 0.9672, 0.9740, 0.9780, 0.9801,
            0.9810, 0.9820, 0.9827, 0.9829, 0.9822, 0.9817, 0.9812, 0.9799, 0.9787, 0.9775
        ])
        p0_rel = 0.0025  # ~62.5 W Grundverlust im aktiven Ladebetrieb bei 25 kW
    else:
        # BAT2AC (dunkelblaue Datenblatt-Kurve PLENTICORE BI 25 G3, p_rel = P_AC / P_AC,r)
        p_knots = np.array([
            0.048, 0.050, 0.075, 0.100, 0.125, 0.150, 0.175, 0.200,
            0.250, 0.300, 0.350, 0.400, 0.500, 0.600, 0.700, 0.800, 0.900, 0.950, 1.000
        ])
        eta_knots = np.array([
            0.9335, 0.9343, 0.9460, 0.9564, 0.9648, 0.9722, 0.9760, 0.9777,
            0.9792, 0.9812, 0.9822, 0.9823, 0.9828, 0.9823, 0.9816, 0.9805, 0.9791, 0.9781, 0.9770
        ])
        p0_rel = 0.0027  # ~67.5 W Grundverlust im aktiven Entladebetrieb bei 25 kW

    eta = np.interp(p_rel, p_knots, eta_knots)

    # Physikalischer Teillastabfall für 0 < p_rel < 4.8% (stetiger Anschluss an p_knots[0])
    k1 = (1.0 / eta_knots[0] - 1.0) - (p0_rel / p_knots[0])
    mask_ultralow = (p_rel > 0.0) & (p_rel < p_knots[0])
    if np.any(mask_ultralow):
        pr = p_rel[mask_ultralow]
        eta[mask_ultralow] = pr / (pr + p0_rel + k1 * pr)

    # Bei Leistung ~0 (Standby) wird 1.0 zurückgegeben; Standby-Verlust (3.5 W) wird separat addiert
    eta[p <= 0.005] = 1.0
    return eta

def get_variable_fees(index):
    """
    Erstellt Vektoren für Netzentgelte und Konzessionsabgaben gemäß GRID_FEE_TARIFF_MODE.
    - 'MODUL_1': Einheitlich FLAT_FEE_MODUL1 (8.39 ct/kWh) und CONCESSION_FEE_STD
    - 'MODUL_3': 0-7 Uhr Low, 15-20 Uhr High, sonst Std
    """
    if GRID_FEE_TARIFF_MODE == 'MODUL_1':
        return np.full(len(index), FLAT_FEE_MODUL1, dtype=float), np.full(len(index), CONCESSION_FEE_STD, dtype=float)
    elif GRID_FEE_TARIFF_MODE == 'MODUL_3':
        grid_fees = []
        concession_fees = []
        for ts in index:
            h = ts.hour
            # 0-7 Uhr bedeutet bis 07:00 (Stunde 0, 1, 2, 3, 4, 5, 6)
            if 0 <= h < 7:
                grid_fees.append(VAR_FEE_LOW)
                concession_fees.append(CONCESSION_FEE_LOW)
            # 15-20 Uhr bedeutet bis 20:00 (Stunde 15, 16, 17, 18, 19)
            elif 15 <= h < 20:
                grid_fees.append(VAR_FEE_HIGH)
                concession_fees.append(CONCESSION_FEE_STD)
            else:
                grid_fees.append(VAR_FEE_STD)
                concession_fees.append(CONCESSION_FEE_STD)
        return np.array(grid_fees, dtype=float), np.array(concession_fees, dtype=float)
    else:
        raise ValueError(f"Unbekannter GRID_FEE_TARIFF_MODE: {GRID_FEE_TARIFF_MODE}")

def generate_synthetic_load(index, pv_power_curve, total_kwh):
    if len(index) == 0: return pd.Series([], index=index)
    if LOAD_RANDOM_SEED is not None:
        np.random.seed(LOAD_RANDOM_SEED)
    hour_of_day = index.hour.values + index.minute.values / 60.0
    
    # 1. Haushalt
    base_profile = 0.2 + 0.15 * np.exp(-((hour_of_day - 10)**2)/8) + 0.2 * np.exp(-((hour_of_day - 19)**2)/6)
    noise = np.random.normal(0, 0.05, len(index))
    household_load = np.maximum(base_profile + noise, 0.1)
    
    # 2. Wärmepumpe
    wp_target_annual_kwh = 6219.0
    day_of_year = index.dayofyear.values
    seasonal_factor = 0.5 * (1 + np.cos((day_of_year - 20) * 2 * np.pi / 365)) 
    daily_wp_factor = 1.0 + 0.4 * np.cos((hour_of_day - 5) * 2 * np.pi / 24) 
    wp_load_raw = seasonal_factor * daily_wp_factor * np.random.uniform(0.5, 1.5, len(index))
    
    # Skalierung auf Zielverbrauch WP
    sim_years = (len(index) * TIME_STEP_HOURS) / (365 * 24)
    if sim_years > 0:
        target_sum_wp = wp_target_annual_kwh * sim_years
        current_sum_wp = wp_load_raw.sum() * TIME_STEP_HOURS
        if current_sum_wp > 0:
            wp_load = wp_load_raw * (target_sum_wp / current_sum_wp)
        else:
            wp_load = wp_load_raw
    else:
        wp_load = wp_load_raw
    
    # 3. E-Auto
    ev_load = np.zeros(len(index))
    unique_days = np.unique(index.date)
    
    ev_target_annual_kwh = 1200.0
    avg_charge_kwh = 15
    daily_charge_prob = (ev_target_annual_kwh / avg_charge_kwh) / 365.0
    daily_charge_prob = np.clip(daily_charge_prob, 0.0, 1.0)
    
    for d in unique_days:
        day_mask = (index.date == d)
        day_pv = pv_power_curve[day_mask]
        
        if np.random.rand() < daily_charge_prob: 
            charge_need_kwh = np.random.uniform(15, 30)
            if day_pv.sum() > 0: 
                 total_day_pv_energy = day_pv.sum() * TIME_STEP_HOURS
            else:
                 total_day_pv_energy = 0
            
            if total_day_pv_energy > 10.0: 
                charge_profile = day_pv / day_pv.sum()
                ev_power_curve = np.clip(charge_profile * charge_need_kwh / TIME_STEP_HOURS, 0, 11.0)
            else:
                start_step = np.random.randint(40, 60) 
                if start_step < len(day_pv):
                    duration_steps = int(charge_need_kwh / 11.0 / TIME_STEP_HOURS)
                    end_step = min(start_step + duration_steps, len(day_pv))
                    ev_power_curve = np.zeros(len(day_pv))
                    ev_power_curve[start_step:end_step] = 11.0 
                else:
                    ev_power_curve = np.zeros(len(day_pv))
            ev_load[day_mask] += ev_power_curve

    total_raw_kw = household_load + wp_load + ev_load
    if total_raw_kw.sum() == 0: scaling_factor = 1
    else: scaling_factor = total_kwh / (total_raw_kw.sum() * TIME_STEP_HOURS)
    
    return pd.Series(total_raw_kw * scaling_factor, index=index, name='Load_kW')

def load_data():
    print("Lade Daten...")
    try:
        # 1. PREIS DATEN
        df_price = pd.read_csv(PRICE_FILE_PATH, skiprows=2, header=None, names=['TimestampStr', 'Price_MWh'], decimal='.') 
        
        # ISO-Format direkt parsen (UTC) und in lokale Zeitzone (Berlin) konvertieren
        df_price['Timestamp'] = pd.to_datetime(df_price['TimestampStr'], utc=True)
        df_price['Timestamp'] = df_price['Timestamp'].dt.tz_convert('Europe/Berlin')
        
        df_price = df_price.dropna(subset=['Timestamp']).set_index('Timestamp').sort_index()
        
        df_price['DayAhead_EUR_kWh'] = df_price['Price_MWh'] / 1000.0
        
        # AW>0-Zeiten gemäß MiSpeL Formel (24)¼ / § 51 EEG:
        if APPLY_NEG_PRICE_ZERO_AW:
            is_aw_positive = df_price['DayAhead_EUR_kWh'] >= 0.0
        else:
            # Bestandsanlage 2023 (< 400 kW): Keine Null-Verringerung nach § 51 Abs. 3 EEG 2023
            is_aw_positive = pd.Series(True, index=df_price.index)

        # LUOX-Verkaufsgebühr (3% netto zzgl. MwSt) fällt ausschließlich auf |DayAhead| an, NICHT auf die Marktprämie
        sell_fee_eur = abs(df_price['DayAhead_EUR_kWh']) * FEE_SELL_RATE * (1 + VAT_RATE)
        price_sell_pv_aw_pos = df_price['DayAhead_EUR_kWh'] + MARKET_PREMIUM_EUR - sell_fee_eur
        price_sell_pv_aw_zero = df_price['DayAhead_EUR_kWh'] - sell_fee_eur
        df_price['Price_Sell_PV'] = np.where(is_aw_positive, price_sell_pv_aw_pos, price_sell_pv_aw_zero)

        # Arbitrage Verkaufspreis mit anteiligen Verkaufsgebühren (keine Marktprämie)
        df_price['Price_Sell_Arb'] = df_price['DayAhead_EUR_kWh'] - sell_fee_eur
        
        # --- PREIS VEKTOREN BAUEN ---
        grid_fees, conc_fees = get_variable_fees(df_price.index)
        df_price['Var_Grid_Fee_Cent'] = grid_fees
        df_price['Concession_Fee_Cent'] = conc_fees
        
        # --- PREISVEKTOREN FÜR OPTIMIERUNG ---
        # Voller Bezugspreis (für Optimierung "Greedy" Ansatz, Rückerstattung erfolgt ex-post)
        # Preis = (Spot + Netzentgelt + Konzession + Umlagen + Stromsteuer + 3% auf |Spot|) * (1 + MwSt) + HKN(brutto)
        full_levies = (df_price['Var_Grid_Fee_Cent'] + df_price['Concession_Fee_Cent'] + LEVIES + ELECTRICITY_TAX) / 100.0
        buy_fee_gross_eur = abs(df_price['DayAhead_EUR_kWh']) * FEE_BUY_RATE * (1 + VAT_RATE)
        
        df_price['Price_Buy_Full'] = (df_price['DayAhead_EUR_kWh'] + full_levies) * (1 + VAT_RATE) + buy_fee_gross_eur + FEE_NON_REFUND / 100.0
        
        # --- MISPEL-ERSTATTUNGSBONUS BEI NETZ-AUSSPEISUNG (2-Bucket-Modell unter A9_MIN) ---
        # Alle Netzladungen in den gemeinsamen Grid-Bucket zahlen einheitlich Price_Buy_Full.
        # Bei Rückspeisung aus dem Grid-Bucket ins Netz (batt2grid_grid) wird der erwartete MiSpeL-Erstattungsbonus
        # pro ausgespeister kWh gutgeschrieben:
        # - 1 kWh Ausspeisung erfordert 1/eta_rt kWh Netzladung (davon 1 kWh = f16, 1/eta_rt - 1 kWh = Verluste f19 -> Summe = f20).
        # - Bei A9_MIN ist der erstattungsfähige Netzentgeltsatz monatskonstant (min_grid_fee_cent: Modul 1 = 8.39 ct, Modul 3 = 0.84 ct).
        # - Umlagen (§ 21 EnFG) werden stets auf f20 erstattet; Netzentgelte & Stromsteuer je nach Flag auf f20 oder f16.
        if GRID_FEE_REFUND_MODE != 'A9_MIN':
            raise ValueError(f"Das 2-Bucket-Modell unterstützt ausschließlich GRID_FEE_REFUND_MODE = 'A9_MIN' (erhalten: {GRID_FEE_REFUND_MODE}).")

        eta_rt = EFF_IN * EFF_OUT
        inv_eta_rt = 1.0 / eta_rt
        min_grid_fee_cent = float(df_price['Var_Grid_Fee_Cent'].min())

        factor_grid = inv_eta_rt if INCLUDE_LOSSES_IN_GRID_FEE_REFUND else 1.0
        factor_tax = inv_eta_rt if INCLUDE_LOSSES_IN_TAX_REFUND else 1.0
        factor_levies = inv_eta_rt  # § 21 Abs. 2 EnFG: Umlagen immer inkl. Speicherverluste (f20)

        # Brutto-MiSpeL-Erstattung je 1 kWh ausgespeistem Arbitrage-Strom (inkl. 19% MwSt)
        refund_per_export_gross_eur = (
            (factor_grid * min_grid_fee_cent + factor_levies * LEVIES + factor_tax * ELECTRICITY_TAX) / 100.0
        ) * (1.0 + VAT_RATE)

        # Marktprämie je 1 kWh bei Verdrängung in Formel (31) (ohne LUOX-Gebühr, nur in AW>0-Zeiten)
        mp_per_export_eur = np.where(is_aw_positive, MARKET_PREMIUM_EUR, 0.0)

        # Risiko-Spread je ausgespeister kWh (Verlust wenn 1 kWh Arbitrage-Export durch f15 in Marktprämie verdrängt wird)
        df_price['Refund_Per_Export_Gross_EUR'] = refund_per_export_gross_eur
        df_price['Risk_Spread_Export_EUR'] = np.maximum(0.0, refund_per_export_gross_eur - mp_per_export_eur)

        df_price = df_price.drop(columns=['TimestampStr', 'Price_MWh'], errors='ignore')
        
        # 2. PV DATEN
        # Datei hat Header (Zeitraum, Leistung [kW]), daher header=0
        df_pv = pd.read_csv(PV_DATA_FILE_PATH, header=0, decimal='.')
        
        # Spalten umbenennen für einheitliche Weiterverarbeitung
        df_pv = df_pv.rename(columns={'Zeitraum': 'Timestamp', 'Leistung [kW]': 'PV_kW'})
        
        # ISO-Format parsen und Zeitzone anpassen
        df_pv['Timestamp'] = pd.to_datetime(df_pv['Timestamp'], utc=True)
        df_pv['Timestamp'] = df_pv['Timestamp'].dt.tz_convert('Europe/Berlin')
        
        df_pv = df_pv.dropna(subset=['Timestamp']).set_index('Timestamp').sort_index()
        df_pv['PV_kW'] = df_pv['PV_kW'].clip(lower=0.0)

    except Exception as e: 
        print(f"Fehler beim Laden der CSVs: {e}")
        return None

    # Join der Daten (beide Indizes sind jetzt 'Europe/Berlin')
    df = df_pv.join(df_price, how='outer', suffixes=('_pv', '_price'))
    
    # --- ZEITRAUM EINSCHRÄNKEN ---
    # 1. Nur Zeitraum mit Day Ahead Daten (Schnittmenge)
    if not df_price.empty:
        df = df.loc[df_price.index.min() : df_price.index.max()]

    # 2. Manuelle Grenzen
    if SIM_START_DATE:
        df = df.loc[SIM_START_DATE:]
    if SIM_END_DATE:
        df = df.loc[:SIM_END_DATE]

    df['DayAhead_EUR_kWh'] = df['DayAhead_EUR_kWh'].ffill().bfill()
    df['Price_Sell_PV'] = df['Price_Sell_PV'].ffill().bfill()
    df['Price_Sell_Arb'] = df['Price_Sell_Arb'].ffill().bfill()
    df['Price_Buy_Full'] = df['Price_Buy_Full'].ffill().bfill()
    df['Refund_Per_Export_Gross_EUR'] = df['Refund_Per_Export_Gross_EUR'].ffill().bfill()
    df['Risk_Spread_Export_EUR'] = df['Risk_Spread_Export_EUR'].ffill().bfill()
    df['Var_Grid_Fee_Cent'] = df['Var_Grid_Fee_Cent'].ffill().bfill()
    df['Concession_Fee_Cent'] = df['Concession_Fee_Cent'].ffill().bfill()
    df['PV_kW'] = df['PV_kW'].fillna(0)
    
    total_sim_hours = (df.index.max() - df.index.min()).total_seconds() / 3600
    if total_sim_hours > 0:
        target_load = ANNUAL_CONSUMPTION_TARGET_KWH * (total_sim_hours / (365*24))
    else: target_load = 100
        
    if os.path.exists(LOAD_PROFILE_FILE_PATH):
        print(f"Lade externes Lastprofil aus: {LOAD_PROFILE_FILE_PATH}")
        df_load = pd.read_csv(LOAD_PROFILE_FILE_PATH, header=0)
        df_load['Timestamp'] = pd.to_datetime(df_load['Timestamp'], utc=True).dt.tz_convert('Europe/Berlin')
        df_load = df_load.dropna(subset=['Timestamp']).set_index('Timestamp').sort_index()
        df_load = df_load[~df_load.index.duplicated(keep='first')]
        load_cols = [c for c in ['Load_kW', 'Household_kW', 'WP_kW', 'EV_kW'] if c in df_load.columns]
        df = df.join(df_load[load_cols], how='left')
        for c in load_cols:
            df[c] = df[c].ffill().bfill().fillna(0.0)
        tot_kwh = df['Load_kW'].sum() * TIME_STEP_HOURS
        hh_kwh = df['Household_kW'].sum() * TIME_STEP_HOURS if 'Household_kW' in df.columns else float('nan')
        wp_kwh = df['WP_kW'].sum() * TIME_STEP_HOURS if 'WP_kW' in df.columns else float('nan')
        ev_kwh = df['EV_kW'].sum() * TIME_STEP_HOURS if 'EV_kW' in df.columns else float('nan')
        print(f"Lastprofil geladen: Gesamt={tot_kwh:.1f} kWh (Haushalt={hh_kwh:.1f} | WP={wp_kwh:.1f} | EV={ev_kwh:.1f} kWh)")
    else:
        print(f"HINWEIS: Externes Lastprofil '{LOAD_PROFILE_FILE_PATH}' nicht gefunden – verwende integrierten synthetischen Fallback.")
        if 'Load_kW' not in df.columns:
            df['Load_kW'] = generate_synthetic_load(df.index, df['PV_kW'].values, target_load)

    # --- MISPEL VERDRÄNGUNGS-PENALTY (empirisch pro Monat, saisonal automatisch oder statisch) ---
    if MISPEL_PENALTY_MODE == 'MONTHLY_EMPIRICAL':
        dilution_factor = df.index.month.map(MONTHLY_DILUTION_FACTORS).astype(float).values
    elif MISPEL_PENALTY_MODE == 'SEASONAL_AUTO':
        pv_surplus = np.maximum(0.0, df['PV_kW'] - df['Load_kW'])
        net_load = np.maximum(0.0, df['Load_kW'] - df['PV_kW'])
        month_key = df.index.strftime('%Y-%m')
        eta_rt = AC_EFFICIENCY * AC_EFFICIENCY

        # Monatlicher Verdrängungsfaktor in [0, 1]: Anteil der Restlast, der durch PV-Speicher-Überschuss gedeckt wird
        monthly_pv_surplus = pv_surplus.groupby(month_key).transform('sum') * eta_rt
        monthly_net_load = net_load.groupby(month_key).transform('sum')
        dilution_factor = np.where(monthly_net_load > 1e-6, np.clip(monthly_pv_surplus / monthly_net_load, 0.0, 1.0), 0.0)
    elif MISPEL_PENALTY_MODE == 'STATIC':
        dilution_factor = np.full(len(df), ESTIMATED_SELF_CONS_SHARE * (1 - ESTIMATED_GRID_SHARE), dtype=float)
    else:
        raise ValueError(f"Unbekannter MISPEL_PENALTY_MODE: {MISPEL_PENALTY_MODE}")

    df['MiSpeL_Dilution_Factor'] = dilution_factor
    df['MiSpeL_Penalty_Export_EUR'] = df['Risk_Spread_Export_EUR'] * dilution_factor
    df['MiSpeL_Bonus_Export_EUR'] = df['Refund_Per_Export_Gross_EUR'] - df['MiSpeL_Penalty_Export_EUR']

    # Effektiver Arbitrage-Verkaufspreis im Optimierer (Spot - Gebühr + erwarteter MiSpeL-Bonus je exportierter kWh)
    df['Price_Sell_Arb_Opt'] = df['Price_Sell_Arb'] + df['MiSpeL_Bonus_Export_EUR']
    # Informativer effektiver Arbitrage-Bezugspreis (für Plots/Vergleichbarkeit: voller Bezug abzgl. Bonus * eta_rt)
    df['Price_Buy_Arb'] = df['Price_Buy_Full'] - df['MiSpeL_Bonus_Export_EUR'] * (EFF_IN * EFF_OUT)
    
    print(f"Daten bereit. Zeitraum: {df.index.min()} bis {df.index.max()}")
    print(f"MiSpeL-Korrektur aktiv (2-Bucket A9_MIN, {MISPEL_PENALTY_MODE}): "
          f"Export-Bonus min={df['MiSpeL_Bonus_Export_EUR'].min()*100:.2f} ct, "
          f"Ø={df['MiSpeL_Bonus_Export_EUR'].mean()*100:.2f} ct, "
          f"max={df['MiSpeL_Bonus_Export_EUR'].max()*100:.2f} ct/kWh (Brutto-Erstattung ohne Verdrängung: {df['Refund_Per_Export_Gross_EUR'].iloc[0]*100:.2f} ct/kWh)")
    return df

# --- 2. OPTIMIERUNG MIT CVXPY (2-Bucket-Modell: Grid + PV) ---

def optimize_window_cvxpy(df_window, initial_soc_grid, initial_soc_pv):
    N = len(df_window)

    # Numerische Bereinigung der Start-SoC-Werte (verhindert sporadisches 'infeasible' durch Solver-Toleranzen wie -1e-8)
    initial_soc_grid = max(0.0, float(initial_soc_grid))
    initial_soc_pv = max(0.0, float(initial_soc_pv))
    start_total_soc = initial_soc_grid + initial_soc_pv
    if start_total_soc > BATTERY_CAPACITY_KWH:
        scale_soc = BATTERY_CAPACITY_KWH / start_total_soc
        initial_soc_grid *= scale_soc
        initial_soc_pv *= scale_soc
        start_total_soc = BATTERY_CAPACITY_KWH
    
    p_buy_full = df_window['Price_Buy_Full'].values
    p_sell_arb = df_window['Price_Sell_Arb'].values
    p_sell_arb_opt = df_window['Price_Sell_Arb_Opt'].values
    p_sell_pv = df_window['Price_Sell_PV'].values
    
    pv = df_window['PV_kW'].values
    load = df_window['Load_kW'].values
    
    # --- VARIABLEN (2 virtuelle Buckets: Grid & PV) ---
    # 1. Grid-Bucket: Einheitlicher Netzstrom-Speicher (zahlt beim Laden Price_Buy_Full; kann später flexibel
    #    ins Haus (batt2load_grid) ODER ins Netz (batt2grid_grid mit MiSpeL-Erstattungsbonus) entladen werden).
    # 2. PV-Bucket: PV-Strom-Speicher (erhält bei Netzeinspeisung Marktprämie, nicht aber Netzentgelt-/Umlagenerstattung).
    grid2batt = cp.Variable(N, nonneg=True)
    pv2batt = cp.Variable(N, nonneg=True)
    
    batt2load_grid = cp.Variable(N, nonneg=True)
    batt2grid_grid = cp.Variable(N, nonneg=True)
    
    batt2load_pv = cp.Variable(N, nonneg=True)
    batt2grid_pv = cp.Variable(N, nonneg=True)
    
    grid2load = cp.Variable(N, nonneg=True)
    pv2load = cp.Variable(N, nonneg=True)
    pv2grid = cp.Variable(N, nonneg=True)
    
    soc_grid = cp.Variable(N+1, nonneg=True)
    soc_pv = cp.Variable(N+1, nonneg=True)
    
    # Prüfe verfügbare Solver (HiGHS kann nur reine MILPs, daher nur bei USE_MILP_PWL_DEADBAND=True)
    installed_solvers = cp.installed_solvers()
    can_use_highs = USE_MILP_PWL_DEADBAND and ('HIGHS' in installed_solvers)
    use_binary = (can_use_highs or 'SCIP' in installed_solvers or 'GUROBI' in installed_solvers)
    
    if use_binary:
        is_charging = cp.Variable(N, boolean=True)
        is_importing = cp.Variable(N, boolean=True)
    
    # --- VEKTORISIERTE CONSTRAINTS (10-100x schnellerer CVXPY-Aufbau als Python-Schleife) ---
    total_charge = grid2batt + pv2batt
    total_discharge = batt2load_grid + batt2grid_grid + batt2load_pv + batt2grid_pv
    z1_import = grid2load + grid2batt
    z1_export = pv2grid + batt2grid_grid + batt2grid_pv

    constraints = [
        # Start-SoC
        soc_grid[0] == initial_soc_grid,
        soc_pv[0] == initial_soc_pv,
        # 1. Bilanz Haushalt
        grid2load + pv2load + batt2load_grid + batt2load_pv == load,
        # 2. Bilanz PV
        pv2load + pv2batt + pv2grid == pv,
        # 3. Batterie-Dynamik (2 virtuelle Buckets: Grid & PV)
        soc_grid[1:] == soc_grid[:-1] + grid2batt * (EFF_IN * TIME_STEP_HOURS) - (batt2load_grid + batt2grid_grid) * (TIME_STEP_HOURS / EFF_OUT),
        soc_pv[1:] == soc_pv[:-1] + pv2batt * (EFF_IN * TIME_STEP_HOURS) - (batt2load_pv + batt2grid_pv) * (TIME_STEP_HOURS / EFF_OUT),
        # 4. Kapazitätslimit
        soc_grid[1:] + soc_pv[1:] <= BATTERY_CAPACITY_KWH,
    ]

    # 5. Leistungs- & Richtungslimits (Z2 Batterie & Z1 Netzanschluss inkl. 30 kW Bezugs-/Einspeiselimit nach VDE-AR-N 4100)
    # Schutz gegen Unlösbarkeit, falls Last/PV selbst einmal über dem Limit lägen (im Heimspeicher-Fall immer << 30 kW)
    eff_import_limit = np.maximum(load, MAX_GRID_IMPORT_KW)
    eff_export_limit = np.maximum(pv, MAX_GRID_EXPORT_KW)
    max_z1_import = np.minimum(load + BATTERY_POWER_KW, eff_import_limit)
    max_z1_export = np.minimum(pv + BATTERY_POWER_KW, eff_export_limit)
    if use_binary:
        constraints.append(total_charge <= BATTERY_POWER_KW * is_charging)
        constraints.append(total_discharge <= BATTERY_POWER_KW * (1 - is_charging))
        # Verhindert physikalisch unmöglichen gleichzeitigen Import & Export am Zweirichtungszähler Z1
        constraints.append(z1_import <= cp.multiply(max_z1_import, is_importing))
        constraints.append(z1_export <= cp.multiply(max_z1_export, 1 - is_importing))
    else:
        constraints.append(total_charge <= BATTERY_POWER_KW)
        constraints.append(total_discharge <= BATTERY_POWER_KW)
        constraints.append(z1_import <= eff_import_limit)
        constraints.append(z1_export <= eff_export_limit)

    # --- VEKTORISIERTE KOSTENFUNKTION ---
    cost_terms = [
        # A. Einkauf: Sämtlicher Netzbezug (Haus + Grid-Bucket) zahlt einheitlich den vollen Bezugspreis
        cp.sum(cp.multiply(grid2load + grid2batt, p_buy_full * TIME_STEP_HOURS)),
        # B. Einnahmen: PV & PV-Bucket -> Marktprämie; Grid-Bucket Export -> Spot abzgl. Gebühr + MiSpeL-Erstattungsbonus
        -cp.sum(cp.multiply(pv2grid + batt2grid_pv, p_sell_pv * TIME_STEP_HOURS)),
        -cp.sum(cp.multiply(batt2grid_grid, p_sell_arb_opt * TIME_STEP_HOURS)),
    ]

    # C. SoC-Deadband-Strafe (12-88% straffrei, quadratischer Anstieg an den Rändern)
    soc_total_vec = (soc_grid[1:] + soc_pv[1:]) / BATTERY_CAPACITY_KWH
    if USE_MILP_PWL_DEADBAND:
        # Stückweise lineare konvexe Sekanten-Approximation (6 Segmente je Rand -> max. Fehler ~0.0002 EUR, reines MILP!)
        d_low = SOC_DEADBAND_LOW - soc_total_vec
        d_high = soc_total_vec - SOC_DEADBAND_HIGH
        soc_pen_low = cp.Variable(N, nonneg=True)
        soc_pen_high = cp.Variable(N, nonneg=True)
        knots_low = np.linspace(0.0, max(SOC_DEADBAND_LOW, 1e-4), 7)
        knots_high = np.linspace(0.0, max(1.0 - SOC_DEADBAND_HIGH, 1e-4), 7)
        for k in range(len(knots_low) - 1):
            x0, x1 = knots_low[k], knots_low[k + 1]
            constraints.append(soc_pen_low >= COST_SOC_QUAD * ((x0 + x1) * d_low - x0 * x1))
        for k in range(len(knots_high) - 1):
            x0, x1 = knots_high[k], knots_high[k + 1]
            constraints.append(soc_pen_high >= COST_SOC_QUAD * ((x0 + x1) * d_high - x0 * x1))
        cost_terms.append(cp.sum(soc_pen_low + soc_pen_high))
    else:
        cost_terms.append(cp.sum(COST_SOC_QUAD * (cp.square(cp.pos(SOC_DEADBAND_LOW - soc_total_vec)) +
                                                  cp.square(cp.pos(soc_total_vec - SOC_DEADBAND_HIGH)))))

    objective = cp.Minimize(cp.sum(cost_terms))
    problem = cp.Problem(objective, constraints)

    # SCIP Parameter Tuning (Fallback / MIQP-Modus)
    scip_params = {
        "limits/gap": SCIP_REL_GAP,
        "limits/absgap": SCIP_ABS_GAP,
        "limits/time": SCIP_TIME_LIMIT
    }

    # Solver-Auswahl (bei MILP bevorzugt HiGHS, sonst SCIP -> GUROBI -> CLARABEL -> ECOS)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=".*Solution may be inaccurate.*")
            if can_use_highs:
                problem.solve(
                    solver=cp.HIGHS,
                    mip_rel_gap=SCIP_REL_GAP,
                    mip_abs_gap=SCIP_ABS_GAP,
                    time_limit=SCIP_TIME_LIMIT,
                    verbose=False
                )
            elif 'SCIP' in installed_solvers:
                problem.solve(solver=cp.SCIP, scip_params=scip_params, verbose=False)
            elif 'GUROBI' in installed_solvers:
                problem.solve(solver=cp.GUROBI)
            elif 'CLARABEL' in installed_solvers:
                problem.solve(solver=cp.CLARABEL)
            elif 'ECOS' in installed_solvers:
                problem.solve(solver=cp.ECOS)
            else:
                problem.solve()
    except cp.error.SolverError as e:
        print(f"WARNUNG: Solver Error in optimize_window_cvxpy ({df_window.index[0]}): {e}")

    res = pd.DataFrame(index=df_window.index)

    has_solution = (
        problem.status in ["optimal", "optimal_inaccurate"]
        or (problem.status == "user_limit" and grid2load.value is not None)
    )

    if not has_solution:
        print(f"WARNUNG: Solver Status '{problem.status}' im Fenster {df_window.index.min()} bis {df_window.index.max()}.")
        print(f"  Diagnose: InitSoC={start_total_soc:.3f}/{BATTERY_CAPACITY_KWH} kWh, MaxPV={df_window['PV_kW'].max():.2f} kW")

        if can_use_highs:
            print("  >> Starte HiGHS-Diagnose-Lauf mit verbose=True für Details...")
            try:
                problem.solve(solver=cp.HIGHS, mip_rel_gap=SCIP_REL_GAP, mip_abs_gap=SCIP_ABS_GAP, time_limit=SCIP_TIME_LIMIT, verbose=True)
            except Exception as e:
                print(f"  Fehler beim Diagnose-Lauf: {e}")
        elif 'SCIP' in installed_solvers:
            print("  >> Starte SCIP-Diagnose-Lauf mit verbose=True für Details...")
            try:
                problem.solve(solver=cp.SCIP, scip_params=scip_params, verbose=True)
            except Exception as e:
                print(f"  Fehler beim Diagnose-Lauf: {e}")

        zero_values = np.zeros(N)
        res['Opt_Grid2Load_kW'] = zero_values
        res['Opt_PV2Load_kW'] = zero_values
        res['Opt_PV2Grid_kW'] = zero_values
        res['Opt_Grid2Batt_kW'] = zero_values
        res['Opt_PV2Batt_kW'] = zero_values
        res['Opt_Batt2Load_kW'] = zero_values
        res['Opt_Batt2Load_Grid_kW'] = zero_values
        res['Opt_Batt2Load_PV_kW'] = zero_values
        res['Opt_Batt2Grid_kW'] = zero_values
        res['Opt_Batt2Grid_PV_kW'] = zero_values
        res['Opt_Batt2Grid_Grid_kW'] = zero_values
        res['Opt_SoC_End_Grid'] = np.full(N, initial_soc_grid)
        res['Opt_SoC_End_PV'] = np.full(N, initial_soc_pv)
        res['Opt_SoC_End_kWh'] = res['Opt_SoC_End_Grid'] + res['Opt_SoC_End_PV']
        for col in ['Log_Cost_Import_EUR', 'Log_Revenue_Export_EUR']:
            res[col] = zero_values
        return res

    res['Opt_Grid2Load_kW'] = grid2load.value
    res['Opt_PV2Load_kW'] = pv2load.value
    res['Opt_PV2Grid_kW'] = pv2grid.value
    
    res['Opt_Grid2Batt_kW'] = grid2batt.value
    res['Opt_PV2Batt_kW'] = pv2batt.value
    
    res['Opt_Batt2Load_Grid_kW'] = batt2load_grid.value
    res['Opt_Batt2Load_PV_kW'] = batt2load_pv.value
    res['Opt_Batt2Load_kW'] = batt2load_grid.value + batt2load_pv.value
    
    res['Opt_Batt2Grid_Grid_kW'] = batt2grid_grid.value
    res['Opt_Batt2Grid_PV_kW'] = batt2grid_pv.value
    res['Opt_Batt2Grid_kW'] = batt2grid_grid.value + batt2grid_pv.value
    
    res['Opt_SoC_End_Grid'] = soc_grid.value[1:]
    res['Opt_SoC_End_PV'] = soc_pv.value[1:]
    res['Opt_SoC_End_kWh'] = res['Opt_SoC_End_Grid'] + res['Opt_SoC_End_PV']
    
    # --- KOSTEN-REPORTING (realer Cashflow VOR ex-post MiSpeL-Erstattungen & MP-Shift) ---
    c_import = (grid2load.value + grid2batt.value) * p_buy_full * TIME_STEP_HOURS
    c_export = ((pv2grid.value + batt2grid_pv.value) * p_sell_pv + \
                (batt2grid_grid.value) * p_sell_arb) * TIME_STEP_HOURS
    
    res['Log_Cost_Import_EUR'] = c_import
    res['Log_Revenue_Export_EUR'] = c_export
    
    return res

# --- 3. HAUPTPROGRAMM ---

if __name__ == "__main__":
    df = load_data()
    if df is not None and not df.empty:
        sim_start = df.index.min().normalize() + timedelta(hours=OPTIMIZATION_TRIGGER_HOUR)
        sim_end = df.index.max()
        last_start = sim_end - timedelta(hours=OPTIMIZATION_HORIZON_HOURS)
        days_sim = (last_start - sim_start).days + 1
        
        print(f"Starte MIP-Simulation (2-Bucket A9_MIN, {GRID_FEE_TARIFF_MODE}) für {days_sim} Tage...")
        
        curr_time = sim_start
        curr_soc_grid = 0.0
        curr_soc_pv = 0.0
        results = []
        
        try:
            for d in range(days_sim):
                if d % 5 == 0: print(f"Tag {d+1}/{days_sim}...")
                window_end = curr_time + timedelta(hours=OPTIMIZATION_HORIZON_HOURS)
                df_win = df.loc[curr_time : window_end - timedelta(minutes=15)].copy()
                if df_win.empty: break
                
                res_df = optimize_window_cvxpy(df_win, curr_soc_grid, curr_soc_pv)
                steps = int(EXECUTION_HOURS / TIME_STEP_HOURS)
                exec_slice = res_df.iloc[:steps].copy()
                
                if len(exec_slice) > 0:
                    results.append(exec_slice)
                    curr_soc_grid = max(0.0, float(exec_slice['Opt_SoC_End_Grid'].iloc[-1]))
                    curr_soc_pv = max(0.0, float(exec_slice['Opt_SoC_End_PV'].iloc[-1]))
                    curr_time += timedelta(hours=EXECUTION_HOURS)
        except ImportError:
            sys.exit(1)
        
        if results:
            full = pd.concat(results)
            df_final = df.loc[full.index].join(full)
            
            # --- MiSpeL / EnWG § 118 BILANZIERUNG (Anlage 1, Basisfall A1, Beschluss 618-25-02 vom 01.10.2026) ---
            print("\nBerechne Bilanz nach MiSpeL (Anlage 1, Basisfall A1, finaler Beschluss 618-25-02)...")
            
            # 1. Viertelstündliche Definition der Zählwerte und Formeln gemäß Anlage 1
            # Z1NB: Netzbezug (Grid2Load + Grid2Batt)
            df_final['Z1NB_kW'] = df_final['Opt_Grid2Load_kW'] + df_final['Opt_Grid2Batt_kW']
            # Z1NE: Netzeinspeisung (PV2Grid + Batt2Grid)
            df_final['Z1NE_kW'] = df_final['Opt_PV2Grid_kW'] + df_final['Opt_Batt2Grid_kW']
            # Z2V: Verbrauch im Speicher (Ladung)
            df_final['Z2V_kW'] = df_final['Opt_Grid2Batt_kW'] + df_final['Opt_PV2Batt_kW']
            # Z2E: Erzeugung im Speicher (Entladung)
            df_final['Z2E_kW'] = df_final['Opt_Batt2Load_kW'] + df_final['Opt_Batt2Grid_kW']

            # Plausibilitätsprüfung: Keine gleichzeitigen Gegenflüsse an Z1/Z2 und Einhaltung Netzanschlusslimits
            simul_z1_steps = int(((df_final['Z1NB_kW'] > 1e-4) & (df_final['Z1NE_kW'] > 1e-4)).sum())
            simul_z2_steps = int(((df_final['Z2V_kW'] > 1e-4) & (df_final['Z2E_kW'] > 1e-4)).sum())
            max_import_kw = float(df_final['Z1NB_kW'].max())
            max_export_kw = float(df_final['Z1NE_kW'].max())
            if simul_z1_steps > 0 or simul_z2_steps > 0:
                print(f"WARNUNG: Gleichzeitige Gegenflüsse erkannt! Z1: {simul_z1_steps} Schritte, Z2: {simul_z2_steps} Schritte.")
            else:
                print(f"Plausibilitätscheck OK: Keine Gegenflüsse an Z1/Z2 | Max. Bezug = {max_import_kw:.2f}/{MAX_GRID_IMPORT_KW:.1f} kW | Max. Einspeisung = {max_export_kw:.2f}/{MAX_GRID_EXPORT_KW:.1f} kW.")
            
            # Formel (1)¼: Zeitgleicher Netzstromverbrauch im Speicher
            df_final['Formel_1_kW'] = np.minimum(df_final['Z1NB_kW'], df_final['Z2V_kW'])
            # Formel (2)¼: Zeitgleiche Netzeinspeisung aus dem Speicher
            df_final['Formel_2_kW'] = np.minimum(df_final['Z1NE_kW'], df_final['Z2E_kW'])
            
            # Formel (23)¼: Grundsätzlich förderfähige Netzeinspeisung von EE-Strom direkt aus EE-Anlage
            df_final['Formel_23_kW'] = df_final['Z1NE_kW'] - df_final['Formel_2_kW']
            # Formel (24)¼: AW>0-Zeiten (bei 2023er Bestandsanlage < 400 kW immer 1; bei Neuanlage ab 25.02.2025: Spot >= 0)
            if APPLY_NEG_PRICE_ZERO_AW:
                df_final['Formel_24'] = (df_final['DayAhead_EUR_kWh'] >= 0.0).astype(int)
            else:
                df_final['Formel_24'] = 1
            # Formel (25)¼: Förderfähige zeitgleiche Netzeinspeisung EE direkt in AW>0-Zeiten
            df_final['Formel_25_kW'] = df_final['Formel_24'] * df_final['Formel_23_kW']
            # Formel (27)¼: Zeitgleiche Netzeinspeisung aus dem Speicher in AW>0-Zeiten
            df_final['Formel_27_kW'] = df_final['Formel_24'] * df_final['Formel_2_kW']
            
            # 2. Kalendermonatliche Saldierungsperiode (Formeln (3) bis (32))
            df_final['Month_Str'] = df_final.index.strftime('%Y-%m')
            
            monthly_results = []
            
            for month_str, df_m in df_final.groupby('Month_Str'):
                # (3) Gesamter Netzbezug im Kalendermonat
                f3 = df_m['Z1NB_kW'].sum() * TIME_STEP_HOURS
                # (4) Gesamte Netzeinspeisung im Kalendermonat
                f4 = df_m['Z1NE_kW'].sum() * TIME_STEP_HOURS
                # (5) Verbrauch im Speicher im Kalendermonat
                f5 = df_m['Z2V_kW'].sum() * TIME_STEP_HOURS
                # (6) Erzeugung im Speicher im Kalendermonat
                f6 = df_m['Z2E_kW'].sum() * TIME_STEP_HOURS
                # (9) Zeitgleicher Netzstromverbrauch im Speicher im Kalendermonat
                f9 = df_m['Formel_1_kW'].sum() * TIME_STEP_HOURS
                # (10) Zeitgleicher Verbrauch von EE-Strom im Speicher im Kalendermonat
                f10 = max(0.0, f5 - f9)
                # (11) Basiswert der zeitgleichen Netzeinspeisung aus Speicher
                f11 = df_m['Formel_2_kW'].sum() * TIME_STEP_HOURS
                # (12) Fremdtankstrom / überschießende Erzeugung (bei Speicher nur > 0 bei SoC-Abbau über Monatsgrenze)
                f12 = max(0.0, f6 - f5)
                # (13) Berücksichtigungsfähige zeitgleiche Netzeinspeisung aus Speicher
                f13 = max(0.0, f11 - f12)
                # (14)A1 Wirkungsgrad der Stromspeicherung im Kalendermonat
                f14 = f6 / f5 if f5 > 0 else 0.0
                # (15) EE-Speichererzeugung im Kalendermonat
                f15 = f14 * f10
                # (16) Saldierungsfähige Netzeinspeisung im Kalendermonat
                f16 = max(0.0, f13 - f15)
                # (17)A1 Verluste im Speicher im Kalendermonat
                f17 = max(0.0, f5 - f6)
                # (18) Anteil der saldierungsfähigen Netzeinspeisung an Speichererzeugung
                f18 = f16 / f6 if f6 > 0 else 0.0
                # (19)A1 Privilegierungsfähige Stromspeicherverluste im Kalendermonat
                f19 = f18 * f17
                # (20) Umlagereduzierende Strommenge im Kalendermonat
                f20 = min(f16 + f19, f3)
                # (21) Umlagebelasteter Netzbezug im Kalendermonat
                f21 = f3 - f20
                
                # Marktprämie / Förderfähige Einspeisung im Kalendermonat
                # (26) Förderfähige Netzeinspeisung EE-Strom direkt in AW>0
                f26 = df_m['Formel_25_kW'].sum() * TIME_STEP_HOURS
                # (28) Grundsätzlich förderfähige Netzeinspeisung von EE-Speichererzeugung
                f28 = min(f13, f15)
                # (29) Zeitgleiche Netzeinspeisung in AW>0 aus Speicher
                f29 = df_m['Formel_27_kW'].sum() * TIME_STEP_HOURS
                # (30) AW>0-Anteil der Netzeinspeisung aus Speicher
                f30 = f29 / f11 if f11 > 0 else 0.0
                # (31) Förderfähige Netzeinspeisung von EE-Speichererzeugung in AW>0
                f31 = f30 * f28
                # (32) Insgesamt förderfähige Netzeinspeisung in AW>0 im Kalendermonat
                f32 = f26 + f31
                
                # Finanzielle Rückerstattungen für Kalendermonat
                qty_refund_grid_m = f20 if INCLUDE_LOSSES_IN_GRID_FEE_REFUND else f16
                qty_refund_tax_m = f20 if INCLUDE_LOSSES_IN_TAX_REFUND else f16

                # Netzentgelterstattung nach MiSpeL Sonderfall A9 (UWnM): niedrigster Netzentgeltsatz mit Netzbezug im Monat
                mask_nb = df_m['Z1NB_kW'] > 1e-6
                eff_grid_fee_m = (df_m.loc[mask_nb, 'Var_Grid_Fee_Cent'].min() / 100.0) if mask_nb.any() else 0.0
                
                # 1. Netzentgelterstattung (§ 118 Abs. 6 S. 3 EnWG)
                refund_grid_m = qty_refund_grid_m * eff_grid_fee_m
                
                # 2. Umlagenerstattung (§ 21 EnFG, § 19 StromNEV) immer auf umlagereduzierende Menge (20) [inkl. Verluste (19)]
                refund_levies_m = f20 * (LEVIES / 100.0)
                
                # 3. Stromsteuererstattung (§ 11a Abs. 3 StromStV)
                refund_tax_m = qty_refund_tax_m * (ELECTRICITY_TAX / 100.0)
                
                # 4. Konzessionsabgabe: Nicht erstattungsfähig
                refund_conc_m = 0.0
                
                # Brutto-Erstattungen inkl. 19% MwSt (realer Privat-Cashflow)
                refund_grid_gross_m = refund_grid_m * (1.0 + VAT_RATE)
                refund_levies_gross_m = refund_levies_m * (1.0 + VAT_RATE)
                refund_tax_gross_m = refund_tax_m * (1.0 + VAT_RATE)
                refund_conc_gross_m = refund_conc_m * (1.0 + VAT_RATE)
                total_refund_gross_m = refund_grid_gross_m + refund_levies_gross_m + refund_tax_gross_m + refund_conc_gross_m
                
                # Physikalische vs. regulatorische Marktprämienmengen (inkl. negativer Abweichungen, ohne LUOX-Gebühr auf MP)
                phys_pv_feedin_aw_gt0_m = (df_m['Formel_24'] * (df_m['Opt_PV2Grid_kW'] + df_m['Opt_Batt2Grid_PV_kW'])).sum() * TIME_STEP_HOURS
                delta_pv_m = f32 - phys_pv_feedin_aw_gt0_m
                rev_corr_mp_m = delta_pv_m * MARKET_PREMIUM_EUR

                # Empfohlener Verdrängungsfaktor für nächsten Durchgang aus Kipppunkt-Abstand (f13 - f15):
                # - delta >= +150 kWh: klar über Kipppunkt -> Grenz-Verdrängung 0.00
                # - delta <= -250 kWh: tief unter Kipppunkt -> volle Verdrängung 1.00
                # - dazwischen: gedämpfte Anpassung (70% Ziel / 30% alter Faktor), gerundet auf 0.05-Schritte
                f13_minus_f15_m = f13 - f15
                used_dil_m = float(df_m['MiSpeL_Dilution_Factor'].mean()) if 'MiSpeL_Dilution_Factor' in df_m.columns else 0.0
                if f13_minus_f15_m >= 150.0:
                    rec_dil_m = 0.0
                elif f13_minus_f15_m <= -250.0:
                    rec_dil_m = 1.0
                else:
                    if f13_minus_f15_m >= 0.0:
                        d_raw = max(0.0, 0.35 * (1.0 - f13_minus_f15_m / 100.0))
                    else:
                        d_raw = min(1.0, 0.35 + 0.65 * (-f13_minus_f15_m / 200.0))
                    rec_dil_m = round((0.30 * used_dil_m + 0.70 * d_raw) * 20.0) / 20.0
                    rec_dil_m = float(np.clip(rec_dil_m, 0.0, 1.0))
                
                monthly_results.append({
                    'Month': month_str,
                    'Month_Num': int(month_str.split('-')[1]),
                    'Steps': len(df_m),
                    'Z1NB_kWh': f3,
                    'Z1NE_kWh': f4,
                    'Z2V_kWh': f5,
                    'Z2E_kWh': f6,
                    'Simul_Grid_Charge_kWh': f9,
                    'EE_Storage_Charge_kWh': f10,
                    'Simul_Grid_Feedin_kWh': f11,
                    'Storage_Efficiency': f14,
                    'EE_Storage_Gen_kWh': f15,
                    'f13_m_f15_kWh': f13_minus_f15_m,
                    'Empf_Dil': rec_dil_m,
                    'Saldierungsfaehig_NE_kWh': f16,
                    'Storage_Losses_kWh': f17,
                    'Privileged_Losses_kWh': f19,
                    'Umlagereduzierend_kWh': f20,
                    'Umlagebelastet_kWh': f21,
                    'Foerderfaehig_EE_Direkt_kWh': f26,
                    'Foerderfaehig_EE_Speicher_kWh': f31,
                    'Foerderfaehig_Total_kWh': f32,
                    'Ref_Grid_EUR': refund_grid_gross_m,
                    'Ref_Lev_EUR': refund_levies_gross_m,
                    'Ref_Tax_EUR': refund_tax_gross_m,
                    'Ref_Conc_EUR': refund_conc_gross_m,
                    'Ref_Tot_EUR': total_refund_gross_m,
                    'Delta_PV_Shift_kWh': delta_pv_m,
                    'Revenue_Corr_MP_EUR': rev_corr_mp_m
                })
                
            df_monthly = pd.DataFrame(monthly_results)
            
            # --- JAHRESAGGREGATION (Formeln (22) und (33)) ---
            sum_z1nb = df_monthly['Z1NB_kWh'].sum()
            sum_z1ne = df_monthly['Z1NE_kWh'].sum()
            sum_z2v = df_monthly['Z2V_kWh'].sum()
            sum_z2e = df_monthly['Z2E_kWh'].sum()
            sum_simul_grid_cons = df_monthly['Simul_Grid_Charge_kWh'].sum()
            sum_simul_grid_feedin = df_monthly['Simul_Grid_Feedin_kWh'].sum()
            sum_ee_storage_charge = df_monthly['EE_Storage_Charge_kWh'].sum()
            sum_ee_storage_gen = df_monthly['EE_Storage_Gen_kWh'].sum()
            
            sum_refundable_export_kwh = df_monthly['Saldierungsfaehig_NE_kWh'].sum()
            sum_total_losses = df_monthly['Storage_Losses_kWh'].sum()
            sum_privileged_losses_kwh = df_monthly['Privileged_Losses_kWh'].sum()
            sum_umlagereduzierend = df_monthly['Umlagereduzierend_kWh'].sum()
            
            # (22) Umlagebelasteter Jahres-Netzbezug
            f22_annual_umlagebelastet = df_monthly['Umlagebelastet_kWh'].sum()
            # (33) Insgesamt förderfähige Netzeinspeisung im Kalenderjahr
            f33_annual_foerderfaehig = df_monthly['Foerderfaehig_Total_kWh'].sum()
            
            total_refund_grid_gross = df_monthly['Ref_Grid_EUR'].sum()
            total_refund_levies_gross = df_monthly['Ref_Lev_EUR'].sum()
            total_refund_tax_gross = df_monthly['Ref_Tax_EUR'].sum()
            total_refund_conc_gross = df_monthly['Ref_Conc_EUR'].sum()
            total_refund_gross = df_monthly['Ref_Tot_EUR'].sum()
            
            total_delta_pv_kwh = df_monthly['Delta_PV_Shift_kWh'].sum()
            total_revenue_correction_mp = df_monthly['Revenue_Corr_MP_EUR'].sum()
            
            physical_grid_charge = df_final['Opt_Grid2Batt_kW'].sum() * TIME_STEP_HOURS
            physical_pv_feedin_kwh = (df_final['Formel_24'] * (df_final['Opt_PV2Grid_kW'] + df_final['Opt_Batt2Grid_PV_kW'])).sum() * TIME_STEP_HOURS
            
            # --- GESAMTKOSTEN (Privat-Cashflow inkl. 19% MwSt auf Bezug, Gebühren, Fixkosten & Erstattungen) ---
            # Skalierungsfaktor auf Jahresbasis (bei exakt 365 Tagen = 35.040 Viertelstunden -> 1.0000)
            sim_years = (len(df_final) * TIME_STEP_HOURS) / 8760.0

            # Feste Jahresgebühren MIT Speicher (brutto inkl. 19% MwSt)
            fixed_batt_annual_gross = (
                LUOX_DV_FIXED_ANNUAL_EUR
                + LUOX_TARIFF_FIXED_ANNUAL_EUR
                - PAR14A_MODUL1_REDUCTION_ANNUAL_EUR
                + MSB_EXTRA_ANNUAL_EUR
            )
            fixed_batt_gross = fixed_batt_annual_gross * sim_years

            # Privat-Cashflow (Einkauf, LUOX-Gebühren, Erstattungen & Fixkosten inkl. 19% MwSt; Einspeisung & MP 0% MwSt)
            cost_import_gross = df_final['Log_Cost_Import_EUR'].sum()
            revenue_privat = df_final['Log_Revenue_Export_EUR'].sum()
            cost_before_refund_gross = cost_import_gross - revenue_privat
            cost_after_refund_var_gross = cost_import_gross - revenue_privat - total_refund_gross - total_revenue_correction_mp
            cost_after_refund_gross = cost_after_refund_var_gross + fixed_batt_gross
            
            # Details für Summary (2-Bucket-Modell: Grid + PV)
            rev_pv_direct = (df_final['Opt_PV2Grid_kW'] * df_final['Price_Sell_PV']).sum() * TIME_STEP_HOURS
            rev_batt_pv = (df_final['Opt_Batt2Grid_PV_kW'] * df_final['Price_Sell_PV']).sum() * TIME_STEP_HOURS
            rev_batt_arb = (df_final['Opt_Batt2Grid_Grid_kW'] * df_final['Price_Sell_Arb']).sum() * TIME_STEP_HOURS
            
            cost_buy_load_direct = (df_final['Opt_Grid2Load_kW'] * df_final['Price_Buy_Full']).sum() * TIME_STEP_HOURS
            cost_buy_grid_batt = (df_final['Opt_Grid2Batt_kW'] * df_final['Price_Buy_Full']).sum() * TIME_STEP_HOURS
            
            sum_pv_direct = df_final['Opt_PV2Grid_kW'].sum() * TIME_STEP_HOURS
            sum_batt_pv = df_final['Opt_Batt2Grid_PV_kW'].sum() * TIME_STEP_HOURS
            sum_batt_arb = df_final['Opt_Batt2Grid_Grid_kW'].sum() * TIME_STEP_HOURS
            sum_batt2load_grid = df_final['Opt_Batt2Load_Grid_kW'].sum() * TIME_STEP_HOURS
            sum_batt2load_pv = df_final['Opt_Batt2Load_PV_kW'].sum() * TIME_STEP_HOURS
            sum_load_direct = df_final['Opt_Grid2Load_kW'].sum() * TIME_STEP_HOURS
            sum_grid_batt = df_final['Opt_Grid2Batt_kW'].sum() * TIME_STEP_HOURS

            # Anteilige Einkaufskosten für Arbitrage-Export (über Ø Netz-Ladepreis & Round-Trip-Wirkungsgrad)
            avg_price_grid_batt = cost_buy_grid_batt / sum_grid_batt if sum_grid_batt > 0 else 0.0
            est_arb_input_kwh = sum_batt_arb / (EFF_IN * EFF_OUT)
            est_cost_buy_arb = est_arb_input_kwh * avg_price_grid_batt
            
            # Referenz ohne Batterie: Bisherige Zählerkaskade (WP + Hausstrom + EEG-Einspeisevergütung)
            # Exakte Energiebilanz aus real gemessenen Kaskaden-Netzbezügen + PV & Gesamtlast:
            # Einspeisung_ohne_Batt = PV_gesamt - Last_gesamt + Netzbezug_gesamt
            pv_total_kwh = df_final['PV_kW'].sum() * TIME_STEP_HOURS
            load_total_kwh = df_final['Load_kW'].sum() * TIME_STEP_HOURS
            base_wp_import_kwh = BASE_WP_IMPORT_ANNUAL_KWH * sim_years
            base_house_import_kwh = BASE_HOUSE_IMPORT_ANNUAL_KWH * sim_years
            base_total_import_kwh = base_wp_import_kwh + base_house_import_kwh
            base_export_kwh = max(0.0, pv_total_kwh - load_total_kwh + base_total_import_kwh)

            # Kontrollwert aus dem 15-min-Profil ohne Batterie (nur zur Info)
            net_load = df_final['Load_kW'] - df_final['PV_kW']
            sim_imp_no_batt_kwh = np.maximum(0, net_load).sum() * TIME_STEP_HOURS
            sim_exp_no_batt_kwh = np.maximum(0, -net_load).sum() * TIME_STEP_HOURS

            base_wp_var_gross = base_wp_import_kwh * BASE_WP_TARIFF_EUR
            base_house_var_gross = base_house_import_kwh * BASE_HOUSE_TARIFF_EUR
            base_fixed_annual_gross = BASE_WP_FIXED_ANNUAL_EUR + BASE_HOUSE_FIXED_ANNUAL_EUR
            base_fixed_gross = base_fixed_annual_gross * sim_years
            base_feedin_rev = base_export_kwh * FIXED_FEED_IN_TARIFF  # 0% MwSt

            cost_base_gross = base_wp_var_gross + base_house_var_gross + base_fixed_gross - base_feedin_rev

            savings_gross = cost_base_gross - cost_after_refund_gross
            annual_savings_gross = savings_gross / sim_years if sim_years > 0 else 0.0

            # Empfohlene MONTHLY_DILUTION_FACTORS (1..12, gewichtet nach Anzahl Viertelstunden bei doppelten Teilmonaten)
            rec_dict_lines = []
            for m_num in range(1, 13):
                sub_m = df_monthly[df_monthly['Month_Num'] == m_num]
                if not sub_m.empty:
                    w_val = float(np.average(sub_m['Empf_Dil'], weights=sub_m['Steps']))
                    w_val = round(w_val * 20.0) / 20.0
                    d_sum = float(sub_m['f13_m_f15_kWh'].sum())
                    rec_dict_lines.append(f"    {m_num:2d}: {w_val:.2f},  # f13-f15 = {d_sum:+.1f} kWh")
                else:
                    fallback_v = MONTHLY_DILUTION_FACTORS.get(m_num, 0.0)
                    rec_dict_lines.append(f"    {m_num:2d}: {fallback_v:.2f},  # (nicht im Zeitraum)")
            rec_dict_str = "MONTHLY_DILUTION_FACTORS = {\n" + "\n".join(rec_dict_lines) + "\n}"
            
            # Verluste Real-Check (getrennt nach LFP-Zellen SoC-abhängig, WR PLENTICORE BI 25 G3 AC2BAT/BAT2AC & 3.5W Standby)
            INVERTER_STANDBY_KW = 0.0035  # 3.5 W Datenblatt PLENTICORE BI 25 G3 im Leerlauf
            soc_start_series = df_final['Opt_SoC_End_kWh'].shift(1).fillna(0.0)
            p_in = (df_final['Opt_Grid2Batt_kW'] + df_final['Opt_PV2Batt_kW']).values
            p_out = (df_final['Opt_Batt2Load_kW'] + df_final['Opt_Batt2Grid_kW']).values

            eff_batt_vec = get_efficiency_curve(soc_start_series.values, BATTERY_CAPACITY_KWH)
            eff_inv_in_vec = get_inverter_efficiency(p_in, BATTERY_POWER_KW, direction='charge')
            eff_inv_out_vec = get_inverter_efficiency(p_out, BATTERY_POWER_KW, direction='discharge')

            # Exakte additive Verlust-Zerlegung (AC -> WR -> DC -> LFP beim Laden; LFP -> DC -> WR -> AC beim Entladen)
            active_in = p_in > 0.005
            active_out = p_out > 0.005
            idle_mask = (~active_in) & (~active_out)

            loss_inv_in = np.where(active_in, p_in * (1.0 - eff_inv_in_vec), 0.0).sum() * TIME_STEP_HOURS
            loss_batt_in = np.where(active_in, (p_in * eff_inv_in_vec) * (1.0 - eff_batt_vec), 0.0).sum() * TIME_STEP_HOURS

            p_dc_out = np.where(active_out, p_out / eff_inv_out_vec, 0.0)
            loss_inv_out = np.where(active_out, p_dc_out - p_out, 0.0).sum() * TIME_STEP_HOURS
            loss_batt_out = np.where(active_out, p_dc_out * (1.0 / eff_batt_vec - 1.0), 0.0).sum() * TIME_STEP_HOURS

            loss_inv_real = loss_inv_in + loss_inv_out
            loss_batt_real = loss_batt_in + loss_batt_out
            loss_standby_real = float(idle_mask.sum()) * INVERTER_STANDBY_KW * TIME_STEP_HOURS
            total_loss_real = loss_batt_real + loss_inv_real + loss_standby_real

            # Gewichtete effektive Wirkungsgrade (Real-Check)
            e_in_total = float(p_in.sum() * TIME_STEP_HOURS)
            e_out_total = float(p_out.sum() * TIME_STEP_HOURS)
            eff_inv_weighted_pct = (1.0 - loss_inv_real / (e_in_total + e_out_total)) * 100.0 if (e_in_total + e_out_total) > 0 else 0.0
            eff_rt_real_pct = (e_out_total / (e_out_total + total_loss_real)) * 100.0 if (e_out_total + total_loss_real) > 0 else 0.0
            lowload_out_share_pct = (float(p_out[active_out & (p_out < 0.05 * BATTERY_POWER_KW)].sum()) / float(p_out[active_out].sum()) * 100.0) if active_out.any() else 0.0

            loss_in_sim = (p_in * (1.0 - AC_EFFICIENCY)).sum() * TIME_STEP_HOURS
            loss_out_sim = (p_out * (1.0 / AC_EFFICIENCY - 1.0)).sum() * TIME_STEP_HOURS
            total_loss_sim = loss_in_sim + loss_out_sim
            diff_loss = total_loss_real - total_loss_sim
            
            # Formatierte Monatstabelle (alle EUR-Werte Brutto inkl. 19% MwSt + Kipppunkt & Empfehlung)
            monthly_table_str = df_monthly[[
                'Month', 'Z1NB_kWh', 'Z1NE_kWh', 'Z2V_kWh', 'Z2E_kWh',
                'Saldierungsfaehig_NE_kWh', 'Privileged_Losses_kWh', 'Umlagereduzierend_kWh',
                'Umlagebelastet_kWh', 'Foerderfaehig_Total_kWh',
                'f13_m_f15_kWh', 'Empf_Dil',
                'Ref_Grid_EUR', 'Ref_Lev_EUR', 'Ref_Tax_EUR', 'Ref_Tot_EUR'
            ]].to_string(index=False, float_format=lambda x: f"{x:9.2f}")

            summary = f"""
=== ERGEBNIS (MiSpeL Abgrenzungsoption A1 - Beschluss 618-25-02 vom 01.10.2026) ===
Zeitraum: {df_final.index.min()} bis {df_final.index.max()}
Regulatorik-Modi: Modell=2-Bucket | Tarif={GRID_FEE_TARIFF_MODE} | Batterie={BATTERY_CAPACITY_KWH:.2f}kWh/{BATTERY_POWER_KW}kW | AW=0 bei Negativpreisen={APPLY_NEG_PRICE_ZERO_AW} | Netzentgelt-Modus={GRID_FEE_REFUND_MODE} | Verluste(f20) Netz={INCLUDE_LOSSES_IN_GRID_FEE_REFUND}, StromSt={INCLUDE_LOSSES_IN_TAX_REFUND} | Penalty={MISPEL_PENALTY_MODE} | Seed={LOAD_RANDOM_SEED}
Plausibilitätscheck (Gegenflüsse): Z1={simul_z1_steps} Schritte, Z2={simul_z2_steps} Schritte
Hinweis: Alle EUR-Beträge = realer Privat-Cashflow (Bezug, LUOX-Gebühren, Fixkosten & Erstattungen inkl. 19% MwSt; Einspeisung, Marktprämie & Speicher-Invest 0% MwSt).
----------------------------------------------------------------------
Referenz OHNE Batterie (Bisherige Zählerkaskade, skaliert auf {sim_years:.4f} Jahre):
- Wärmepumpe ({BASE_WP_TARIFF_EUR*100:.2f} ct/kWh + {BASE_WP_FIXED_ANNUAL_EUR:.2f} EUR/a): {base_wp_import_kwh:.1f} kWh -> {base_wp_var_gross:.2f} EUR + {BASE_WP_FIXED_ANNUAL_EUR*sim_years:.2f} EUR Grundpreis
- Hausstrom  ({BASE_HOUSE_TARIFF_EUR*100:.2f} ct/kWh + {BASE_HOUSE_FIXED_ANNUAL_EUR:.2f} EUR/a): {base_house_import_kwh:.1f} kWh -> {base_house_var_gross:.2f} EUR + {BASE_HOUSE_FIXED_ANNUAL_EUR*sim_years:.2f} EUR Grundpreis
- Einspeisung ohne Batterie (exakte Bilanz: PV {pv_total_kwh:.1f} - Last {load_total_kwh:.1f} + Bezug {base_total_import_kwh:.1f}): {base_export_kwh:.1f} kWh -> -{base_feedin_rev:.2f} EUR (ESV {FIXED_FEED_IN_TARIFF*100:.2f} ct)
  (Kontrollwert 15-min-Lastprofil ohne Batterie: Bezug {sim_imp_no_batt_kwh:.1f} kWh | Einspeisung {sim_exp_no_batt_kwh:.1f} kWh)
- Summe Fixkosten alte Kaskade:                      {base_fixed_gross:.2f} EUR
=> Endkosten OHNE Batterie (Referenz):               {cost_base_gross:.2f} EUR
----------------------------------------------------------------------
Feste Jahresgebühren & Entlastungen MIT Batterie (skaliert auf {sim_years:.4f} Jahre, inkl. 19% MwSt):
- LUOX Direktvermarktung fix:                        +{LUOX_DV_FIXED_ANNUAL_EUR*sim_years:.2f} EUR
- LUOX Dynamischer Stromtarif Grundpreis:            +{LUOX_TARIFF_FIXED_ANNUAL_EUR*sim_years:.2f} EUR
- Pauschale Netzentgeltreduzierung (§ 14a Modul 1):  -{PAR14A_MODUL1_REDUCTION_ANNUAL_EUR*sim_years:.2f} EUR
- Mehrkosten Messstellenbetrieb (Z2/iMSys-Delta):    +{MSB_EXTRA_ANNUAL_EUR*sim_years:.2f} EUR
- Summe Fixkosten mit Batterie:                      {fixed_batt_gross:.2f} EUR  (Delta ggü. Kaskade: {fixed_batt_gross - base_fixed_gross:+.2f} EUR)
----------------------------------------------------------------------
Zwischenstand mit Batterie VOR MiSpeL-Erstattungen, MP-Shift & Fixkosten:
- Einkauf - Einnahmen:                               {cost_before_refund_gross:.2f} EUR

Details Einnahmen (Spot/MP 0% MwSt, abzgl. {FEE_SELL_RATE*100:.0f}% LUOX-Gebühr inkl. 19% MwSt):
- PV Direktvermarktung mit Marktprämie: {rev_pv_direct:.2f} EUR; {sum_pv_direct:.2f} kWh
- Speicher PV-Bucket Direktvermarktung mit Marktprämie: {rev_batt_pv:.2f} EUR; {sum_batt_pv:.2f} kWh
- Arbitrage Reinerlöse (Grid-Bucket): {rev_batt_arb:.2f} EUR; {sum_batt_arb:.2f} kWh
- Summe Einnahmen: {revenue_privat:.2f} EUR

Details Einkauf (inkl. 19% MwSt):
- Direktverbrauch Netz: {cost_buy_load_direct:.2f} EUR; {sum_load_direct:.2f} kWh
- Speicher Beladung (Netz, Grid-Bucket): {cost_buy_grid_batt:.2f} EUR; {sum_grid_batt:.2f} kWh
  (davon ausgespeist: Grid-Haus {sum_batt2load_grid:.2f} kWh | Grid-Arbitrage {sum_batt_arb:.2f} kWh | PV-Haus {sum_batt2load_pv:.2f} kWh)
- Summe Einkauf: {cost_import_gross:.2f} EUR

Ertrag/Kosten pro kWh aufgetrennt nach Buckets:
- PV Direktvermarktung mit Marktprämie: {rev_pv_direct/sum_pv_direct if sum_pv_direct>0 else 0:.4f} EUR/kWh
- Speicher PV-Bucket Direktvermarktung mit Marktprämie: {rev_batt_pv/sum_batt_pv if sum_batt_pv>0 else 0:.4f} EUR/kWh
- Arbitrage (Erlös + Erstattung - ant. Einkauf, ohne MP-Shift): {(rev_batt_arb + total_refund_gross - est_cost_buy_arb)/sum_batt_arb if sum_batt_arb>0 else 0:.4f} EUR/kWh
- Arbitrage (inkl. MP-Shift): {(rev_batt_arb + total_refund_gross + total_revenue_correction_mp - est_cost_buy_arb)/sum_batt_arb if sum_batt_arb>0 else 0:.4f} EUR/kWh

- Direktverbrauch Netz: {cost_buy_load_direct/sum_load_direct if sum_load_direct>0 else 0:.4f} EUR/kWh
- Speicher Beladung (Netz, Grid-Bucket): {avg_price_grid_batt:.4f} EUR/kWh

--- VERLUST-ANALYSE ---
Verluste Simulation (Konstant {AC_EFFICIENCY*100:.1f}% einseitig / {AC_EFFICIENCY*AC_EFFICIENCY*100:.1f}% RT): {total_loss_sim:.2f} kWh
Verluste Real-Check gesamt (eff. RT-WG {eff_rt_real_pct:.1f}%):                 {total_loss_real:.2f} kWh
  - davon LFP-Zellen (SoC-abhängig 94.7-98.25% einseitig):       {loss_batt_real:.2f} kWh
  - davon WR PLENTICORE BI 25 G3 (AC2BAT/BAT2AC, Ø {eff_inv_weighted_pct:.1f}% einseitig): {loss_inv_real:.2f} kWh  (Teillast-Entladeanteil <5% P_r: {lowload_out_share_pct:.1f}%)
  - davon Leerlauf-Standby ({INVERTER_STANDBY_KW*1000:.1f} W, {int(idle_mask.sum())} Viertelstunden):    {loss_standby_real:.2f} kWh
Abweichung (Real-Check - Simulation):                             {diff_loss:+.2f} kWh

--- MONATLICHE MISPEL-SALDIERUNG (Anlage 1, Basisfall A1) ---
(Hinweis Spalten: Ref_*_EUR = Erstattungen inkl. 19% MwSt | f13_m_f15_kWh = Kipppunkt-Abstand | Empf_Dil = empfohlener Faktor nächster Lauf)
{monthly_table_str}

--- EMPFOHLENE MONTHLY_DILUTION_FACTORS FÜR NÄCHSTEN DURCHGANG (Copy-Paste) ---
{rec_dict_str}

--- JAHRESWERTE MISPEL-BILANZIERUNG ---
Gesamter Netzbezug (Z1NB, Formel 3): {sum_z1nb:.2f} kWh
Gesamte Netzeinspeisung (Z1NE, Formel 4): {sum_z1ne:.2f} kWh
Gesamtladung Speicher (Z2V, Formel 5): {sum_z2v:.2f} kWh
Gesamtentladung Speicher (Z2E, Formel 6): {sum_z2e:.2f} kWh

Davon physikalisch aus Netz geladen (Solver): {physical_grid_charge:.2f} kWh
Davon zeitgleicher Netzbezug Speicher (Z1NB n Z2V, Formel 9): {sum_simul_grid_cons:.2f} kWh
-> Differenz durch Speichervorrang: {sum_simul_grid_cons - physical_grid_charge:.2f} kWh

Zeitgleicher EE-Verbrauch im Speicher (Formel 10): {sum_ee_storage_charge:.2f} kWh
EE-Speichererzeugung (Formel 15): {sum_ee_storage_gen:.2f} kWh
Zeitgleiche Netzeinspeisung aus Speicher (Z1NE n Z2E, Formel 11): {sum_simul_grid_feedin:.2f} kWh

=> Saldierungsfähige Netzeinspeisung (Formel 16): {sum_refundable_export_kwh:.2f} kWh
=> Speicherverluste gesamt (Formel 17): {sum_total_losses:.2f} kWh
=> Privilegierungsfähige Speicherverluste (Formel 19): {sum_privileged_losses_kwh:.2f} kWh
=> Umlagereduzierende Strommenge (Formel 20): {sum_umlagereduzierend:.2f} kWh
=> Verbleibender umlagebelasteter Jahres-Netzbezug (Formel 22): {f22_annual_umlagebelastet:.2f} kWh
=> Insgesamt förderfähige Jahres-Netzeinspeisung in AW>0 (Formel 33): {f33_annual_foerderfaehig:.2f} kWh

--- REGULATORISCHER PV-STROM-SHIFT (AW>0) ---
Physikalisch geförderte Einspeisung in AW>0: {physical_pv_feedin_kwh:.2f} kWh
Regulatorisch förderfähige Einspeisung in AW>0 (Formel 33): {f33_annual_foerderfaehig:.2f} kWh
-> Fördermengen-Differenz (Regulatorisch - Physikalisch): {total_delta_pv_kwh:+.2f} kWh
=> Erlöskorrektur Marktprämie (Shift): {total_revenue_correction_mp:+.2f} EUR

--- RÜCKERSTATTUNGEN (Monatlich saldiert, inkl. 19% MwSt) ---
- Netzentgelte (§ 118 Abs. 6 S. 3 EnWG, {GRID_FEE_REFUND_MODE}, {'f20' if INCLUDE_LOSSES_IN_GRID_FEE_REFUND else 'f16'}): {total_refund_grid_gross:.2f} EUR
- Konzessionsabgaben (KAV): {total_refund_conc_gross:.2f} EUR (Nicht erstattungsfähig)
- Umlagen (§ 21 EnFG, immer f20 inkl. Verlustprivileg): {total_refund_levies_gross:.2f} EUR
- Stromsteuer (§ 11a Abs. 3 StromStV, {'f20' if INCLUDE_LOSSES_IN_TAX_REFUND else 'f16'}): {total_refund_tax_gross:.2f} EUR
- = Summe Rückerstattungen (inkl. 19% MwSt): {total_refund_gross:.2f} EUR
- + Erlöskorrektur Marktprämie (Shift): {total_revenue_correction_mp:+.2f} EUR
----------------------------------------------------------------------
Summe Rückerstattungen & MP-Shift:                   {total_refund_gross + total_revenue_correction_mp:.2f} EUR

--- FINALES ERGEBNIS (PRIVAT-CASHFLOW NACH ERSTATTUNGEN, MP-SHIFT & FIXKOSTEN) ---
- Endkosten mit Batterie variabel (ohne Fixkosten):  {cost_after_refund_var_gross:.2f} EUR
- + Fixkosten mit Batterie:                          {fixed_batt_gross:+.2f} EUR
- = Endkosten mit Batterie gesamt:                   {cost_after_refund_gross:.2f} EUR
- Endkosten OHNE Batterie (alte Kaskade):            {cost_base_gross:.2f} EUR
=> Gewinn / Ersparnis ggü. alter Kaskade:            {savings_gross:.2f} EUR  ({annual_savings_gross:.2f} EUR/a)

--- Amortisationszeit (Invest 0% MwSt nach § 12 Abs. 3 UStG) ---
- Speicherkapazität: {BATTERY_CAPACITY_KWH:.2f} kWh
- Speicherleistung: {BATTERY_POWER_KW:.2f} kW
- Investitionskosten: {INVEST_EUR:.2f} EUR
- Amortisationsjahre: {INVEST_EUR/annual_savings_gross if annual_savings_gross > 0 else float('inf'):.2f} a
"""
            print(summary)
            
            with open(SUMMARY_EXPORT_FILE, 'w', encoding='utf-8') as f:
                f.write(summary)
            print(f"Summary gespeichert in: {SUMMARY_EXPORT_FILE}")

            # Datentypen optimieren um Dateigröße zu reduzieren (float64 -> float32)
            # float32 hat ca. 7 signifikante Stellen, was für das Log völlig ausreicht.
            for col in df_final.select_dtypes(include=['float64']).columns:
                df_final[col] = df_final[col].astype('float32')
            
            df_final.to_csv(LOG_EXPORT_FILE, sep=',', decimal='.')
            print(f"Detail-Log gespeichert in: {LOG_EXPORT_FILE}")
