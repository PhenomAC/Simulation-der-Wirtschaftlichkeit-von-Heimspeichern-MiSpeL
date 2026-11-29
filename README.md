# Simulation der Wirtschaftlichkeit von Heimspeichern (MiSpeL / § 118 Abs. 6 EnWG)

![Beispielvisualisierung](Beispielvisualisierung.svg)

Dieses Repository enthält Python-Skripte zur wirtschaftlichen Simulation und Visualisierung eines AC-gekoppelten Heimspeichers in Kombination mit einer PV-Anlage unter den Rahmenbedingungen des **finalen MiSpeL-Beschlusses der Bundesnetzagentur (Beschluss 618-25-02 vom 01.10.2026, Anlage 1, Basisfall A1 / Sonderfall A9)** sowie **§ 118 Abs. 6 EnWG** und **§ 14a EnWG (Modul 1 & Modul 3)**.

Der Fokus liegt auf dem **Mischbetrieb** eines Heimspeichers aus:
- Eigenverbrauchsoptimierung (PV-Strom & zeitversetzter Netzstrombezug),
- zeitversetzter PV-Direktvermarktung inkl. Marktprämie und
- Arbitrage-Handel mit Netzstrom an der EPEX Day-Ahead-Börse (15-Minuten-Raster).

Weiterführende Informationen der Bundesnetzagentur zu MiSpeL:  
https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/ErneuerbareEnergien/EEG_Aufsicht/MiSpeL/start.htm

---

## Regulatorischer Hintergrund (Finaler Beschluss 618-25-02)

### Das Problem: „Ausschließlichkeit“
Bisher mussten Betreiber zwischen zwei starren Modellen wählen:
- **Reiner EE-Speicher:** Nur PV-Strom laden (EEG-Vergütung/Marktprämie möglich, kein Netzstrom-Laden).
- **Reiner Netz-Speicher:** Nur Netzstrom laden (Netzentgelt-/Umlagenbefreiung möglich, keine EEG-Förderung).

### Die Lösung: Abgrenzungsoption (Anlage 1, Basisfall A1)
Durch die MiSpeL-Festlegung wird ein Mischbetrieb über **rechnerische Abgrenzung** auf Basis von 15-Minuten-Zählwerten (`Z1NB`, `Z1NE`, `Z2V`, `Z2E`) ermöglicht:

1. **Kalendermonatliche Saldierung (Formeln `(1)¼` bis `(33)`):** Die Abgrenzung von EE-Strom, saldierungsfähiger Netzeinspeisung, privilegierten Speicherverlusten und förderfähigen PV-Mengen erfolgt monatsweise und wird zum Jahresergebnis aggregiert.
2. **Gewillkürte Vorrangregelung:** Bei zeitgleichem Netzbezug und Speicherladung gilt der Netzbezug rechnerisch vorrangig als Speicherladung (`min(Z1NB, Z2V)`). Analog gilt bei zeitgleicher Netzeinspeisung und Speicherentladung die Ausspeisung vorrangig als Netzeinspeisung (`min(Z1NE, Z2E)`).
3. **Netzentgelterstattung nach Sonderfall A9 (`UWnM`):** Bei zeitvariablen Netzentgelten (§ 14a EnWG Modul 3) wird für die saldierungsfähige Ausspeisung der **niedrigste im Kalendermonat bezogene Netzentgeltsatz** erstattet. Über `GRID_FEE_TARIFF_MODE` lässt sich direkt zwischen **Modul 1** (einheitliches Netzentgelt) und **Modul 3** (zeitvariabel) vergleichen.
4. **Verlustprivileg (Formeln `19` & `20`):** Umlagen nach § 21 EnFG werden stets inkl. privilegierungsfähiger Speicherverluste erstattet (`Formel 20`). Für Netzentgelte (§ 118 Abs. 6 S. 3 EnWG) und Stromsteuer (§ 11a Abs. 3 StromStV) ist der Einbezug der Verluste über Flags konfigurierbar.
5. **Konzessionsabgabe (KAV), Stromsteuer & MwSt:**
   - Die **Konzessionsabgabe** wird im Modell als **nicht erstattungsfähig** behandelt.
   - Die **Stromsteuer** ist mit **`0,1 ct/kWh`** voreingestellt (Annahme der geplanten Absenkung ab 2027; im Skript frei anpassbar).
   - Alle Beträge bilden den **realen Privat-Cashflow** ab: Strombezug, variable/fixe Tarif- & Vermarktungsgebühren sowie Erstattungen inkl. **19 % MwSt**; Einspeiseerlöse, Marktprämie und Speicher-Investition (§ 12 Abs. 3 UStG) mit **0 % MwSt**.
6. **Marktprämie & `AW>0`-Zeiten (§ 51 EEG):** Über `APPLY_NEG_PRICE_ZERO_AW` kann zwischen Bestandsanlage (`False`, Vergütung auch bei negativen Börsenpreisen) und Neuanlage ab 25.02.2025 (`True`, `AW = 0` ab erster negativer Viertelstunde / Solarspitzengesetz) umgeschaltet werden.

---

## Funktionsweise der Simulation

### 1. Optimierungsmodell (2-Bucket-MILP mit Rolling Horizon)
`mispel_simulation.py` berechnet den optimalen Speicherfahrplan im **15-Minuten-Raster** mit `cvxpy` im **Rolling Horizon**:
- **34 h Optimierungshorizont**, tägliche Ausführung der ersten **24 h** (analog zur Day-Ahead-Veröffentlichung gegen 14 Uhr).
- **2-Bucket-Modell (Grid-Bucket & PV-Bucket):** Da der erstattungsfähige Netzentgeltsatz unter `A9_MIN` monatskonstant ist, wird der Speicher in zwei virtuelle Töpfe unterteilt:
  - ⚪ **Grid-Bucket (Netzstrom):** Zahlt beim Laden den vollen Bezugspreis und kann flexibel ins Haus oder – unter Gutschrift des erwarteten MiSpeL-Erstattungsbonus – zurück ins Netz entladen werden.
  - 🟢 **PV-Bucket (PV-Strom):** Kostenlose Ladung aus PV-Überschuss; Eigenverbrauch oder zeitversetzte Direktvermarktung mit Marktprämie.
- **Physikalische & regulatorische Nebenbedingungen:**
  - Verbot gleichzeitigen Ladens/Entladens an der Batterie (`Z2`) sowie gleichzeitigen Netzbezugs/-exports am Zweirichtungszähler (`Z1`).
  - Netzanschlusslimit am Verknüpfungspunkt `Z1` (`MAX_GRID_IMPORT_KW` / `MAX_GRID_EXPORT_KW = 30 kW`, 44 A Direktmessung nach VDE-AR-N 4100).
- **Batterieschonung (SoC-Deadband 12–88 %):** Zwischen 12 % und 88 % SoC arbeitet der Speicher straffrei; an den Rändern greift eine konvexe Strafe. Standardmäßig wird diese stückweise linear approximiert (`USE_MILP_PWL_DEADBAND = True`), sodass das Problem als reines **MILP mit HiGHS** 5–15× schneller gelöst wird als im exakten quadratischen MIQP-Modus (`SCIP`).
- **Monatliche Verdrängungs-Penalty:** Da der 34h-Solver die monatliche MiSpeL-Verdrängung (`Formel 16 = max(0, (13) - (15))`) nicht direkt voraussieht, nutzt er monatliche Schattenpreis-Faktoren (`MONTHLY_EMPIRICAL`, `SEASONAL_AUTO` oder `STATIC`) und gibt am Ende jedes Laufs direkt kalibrierte Empfehlungen für den nächsten Durchgang aus.

### 2. Wirtschaftlichkeits- & Verlust-Real-Check
Nach dem Optimierungslauf führt das Skript eine vollständige Ex-post-Auswertung durch:
- **Exakte kalendermonatliche MiSpeL-Bilanzierung** inkl. Übersichtstabelle aller Monate und Jahresaggregation (`Formeln 22` & `33`).
- **Vollständige Privat-Cashflow- & Amortisationsrechnung:** Berücksichtigt feste Jahresgebühren (Direktvermarktung, dynamischer Stromtarif, § 14a Modul-1-Pauschale, Messstellenbetrieb) im Vergleich zur bisherigen Zählerkaskade (Wärmepumpe + Hausstrom + EEG-Einspeisevergütung) sowie die Speicher-Investition.
- **Realistischer Verlust-Check:** Vergleicht den konstanten Optimierer-Wirkungsgrad ex-post mit einer SoC-abhängigen LFP-Zellkurve, einer leistungsabhängigen Wechselrichter-Teillastkennlinie (AC2BAT/BAT2AC) und Leerlauf-Standby-Verlusten.

---

## Enthaltene Skripte

| Datei | Beschreibung |
| :--- | :--- |
| `mispel_simulation.py` | Hauptskript: Rolling-Horizon-Optimierung, monatliche MiSpeL-Abrechnung (Beschluss 618-25-02), Wirtschaftlichkeits- & Verlustanalyse. Erzeugt eine `simulation_summary_*.txt` und eine `simulation_log_*.csv`. |
| `plot_simulation.py` | Visualisiert ein gewünschtes Zeitfenster aus dem Simulations-Log (Strompreise, 2-Bucket-SoC mit Deadband, Leistungsbilanz). Lädt mit `LOG_FILE_PATH = None` automatisch die neueste Log-Datei im Ordner. |
| `PV Daten zusammenfassen.py` | Hilfsskript zum Zusammenführen einzelner wöchentlicher PV-CSV-Exporte (aus dem Unterordner `PV Daten wochen`) in eine durchgängige `zusammengefasste_pv_daten_komplett.csv` im ISO-8601-Format. |

---

## Installation & Nutzung

### 1. Voraussetzungen
- Python 3.10+
- Empfohlene Bibliotheken (inkl. schnellem Open-Source-MILP-Solver **HiGHS**):
  ```bash
  pip install pandas numpy cvxpy highspy matplotlib
  ```
  *(Optional: Für den exakten quadratischen MIQP-Modus `USE_MILP_PWL_DEADBAND = False` wird zusätzlich `SCIP` benötigt, z. B. via `pip install "cvxpy[SCIP]"`.)*

### 2. Eingabedaten vorbereiten
- **Day-Ahead Strompreise (15-Minuten-Raster):** z. B. von [energy-charts.info](https://www.energy-charts.info/) als CSV (EPEX Spot 15-min, ISO-8601-Zeitstempel).
- **PV-Ertragsdaten (15-Minuten-Raster):** CSV mit Spalten `Zeitraum` (ISO 8601) und `Leistung [kW]` – aus der eigenen Anlage (ggf. über `PV Daten zusammenfassen.py`), PVGIS oder skalierten Regionaldaten.
- **Lastprofil (optional):** Liegt eine `lastprofil_15min.csv` im Ordner, wird sie automatisch eingelesen; andernfalls erzeugt das Skript automatisch ein reproduzierbares synthetisches Lastprofil (Haushalt + Wärmepumpe + E-Auto).

### 3. Parameter anpassen & starten
Die voreingestellten Werte im oberen Konfigurationsblock von `mispel_simulation.py` (z. B. 25 kW Wechselrichter, modularer LFP-Speicher, LUOX-Tarif-/DV-Gebühren, Netzentgelte Modul 1/3, Referenz-Zählerkaskade, Stromsteuer 2027) bilden ein konkretes Praxisbeispiel ab und können direkt an die eigene Anlage angepasst werden.

Simulation starten:
```bash
python mispel_simulation.py
```

Ergebnisse visualisieren:
```bash
python plot_simulation.py
```

---

## Disclaimer
Dieses Projekt dient der privaten technischen und wirtschaftlichen Modellierung. Es stellt keine Rechts- oder Steuerberatung dar. Insbesondere steuerliche Detailfragen sowie künftige Gesetzesänderungen (z. B. die angenommene Stromsteuerabsenkung ab 2027) sind Annahmen und erfolgen ohne Gewähr.
