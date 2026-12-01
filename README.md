# Bis wohin helfen mehr Läufe? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-eingabemodell-auswahl-demo.streamlit.app/)**

Eine Demo der Reihe „Die beste Variante wählen erklärt“ (Teilgebiet der Simulationsoptimierung: Auswahl aus endlich vielen Varianten) für die Website
„Sebastian Hanisch – Operations Research und Machine Learning“. Wer die beste Variante mit Simulation sucht, muss die Eingaben der Simulation, etwa Ankunfts- und Bedienraten,
aus Daten schätzen. Auswahlverfahren sagen dann etwas über das **geschätzte** Modell zu. Die Demo misst an einer simulierten Lkw-Abfertigung mit exakt bekannter Wahrheit,
bis zu welcher Trefferquote **mehr Läufe** helfen, und was die Grenze verschiebt. Die Verfahren und der Effekt sind bekannt (input uncertainty); eine Neuheit wird nicht behauptet.

## Warum dieses Problem

Mehr Replikationen verringern den Zufall der Simulation. Den Fehler in den geschätzten Eingaben verringern sie nicht: Jeder Lauf benutzt dieselben falschen Raten.
Die Frage ist, wie groß dieser Rest ist, wann er wirkt und ob man ihn mit klügeren Entscheidungen oder besser verteilten Daten statt mit mehr Daten loswird.

## Kernaussage

**Wer die geschätzten Raten einsetzt, als wären sie wahr, kommt an der Lkw-Abfertigung gegen die Wahrheit selbst mit unendlich vielen Läufen nur auf eine Trefferquote PGS(2)
über viele Datensätze von 75,2 / 80,8 / 94,4 % bei m = 50 / 100 / 500 Beobachtungen je Quelle; eine Regel, die die Unsicherheit der Raten mitrechnet („kleinster Median“),
kam in der Messung (Ersatzmodell) bis 2,3 Punkte darüber. In allen 15 vorgerechneten Zellen mit echten Verfahren (m = 100 und 500) lag die PGS(2) nicht über dieser Grenze, und in jeder
der vier gemessenen Reihen lag der größte Aufwand näher an der Grenze derselben Datensätze als der kleinste (nicht bei jedem Schritt; bei KN ist der Unterschied nicht
gesichert). Unter den geprüften Mitteln verschoben mehr Daten die PGS(2) am stärksten. Im Mittel ist der Schaden hier klein, aber schief verteilt.**

Gilt nur mit:

* **Modell:** Die Ankunftsrate λ und die drei Bedienraten werden je aus m Beobachtungen geschätzt (Maximum Likelihood); die exponentielle Verteilungsform und alles Übrige stimmen (**nur Parameterfehler**).
  „Trefferquote“ ist ein Anteil über viele Datensätze; für **einen** Datensatz ist die Wahl bei unendlich vielen Läufen nur richtig oder falsch. Die **Grenze** ist die
  Trefferquote der **Grenzwahl**, bei der die Schätzwerte eingesetzt werden; sie ist keine Schranke für jede Entscheidungsregel. Im Ersatzmodell lag „kleinster Median“ bei
  m = 50 um 2,3 Punkte (PGS(2) 77,5 statt 75,2 %) und bei m = 100 um 1,1 Punkte (82,0 statt 80,9 %) darüber.
* **Kennzahl:** **PGS(2)** heißt: Die gewählte ist **wahr weniger als 2** teurer als die beste (an dieser Anlage dasselbe wie PGS(1), weil die drittbeste 3,231 zurückliegt). Die PCS taugt hier nicht: Wegen eines Beinahe-Gleichstands der zwei
  besten (0,111) liegt sie bei 39,4 % (m = 50) bis 53,3 % (m = 2 000). Beim weiten Ziel **PGS(5)** liegt die Grenze viel höher: 96,5 / 99,1 / 100,0 % (m = 50 / 100 / 500; bei m = 500 in allen 4 000 Datensätzen erfüllt).
  Bei m = 2 000 liegt PGS(2) bei 99,7 %.
* **Herkunft der Grenzwerte:** je m exakt gerechnet (Markov-Kette) auf 4 000 Datensätzen; Standardfehler bei PGS höchstens 0,7, bei der PCS höchstens 0,8 Punkte.
* **Endlich viele Läufe:** nur m = 100 und 500; gleich verteiltes Budget und KN (n0 = 20, nicht abgestimmt). Beim größten Aufwand lag jede Reihe höchstens 2,4 Standardfehler unter der Grenze auf denselben Datensätzen.
  Das ist eine Messung, kein Satz. **Gegenlage:** In der PCS lagen 2 der 15 Zellen knapp darüber (+0,15 und +0,30 Punkte, je 0,2 Standardfehler). Bei m = 500 bringen 10 → 1 000 Läufe je Verteilung 77,8 → 93,0 %.
* **Zusage:** Was KN „im geschätzten Modell“ erreicht, ist gemessen: KN hat keine PGS-Zusage, und die Schichtkosten sind nicht normal. Rinott unter geschätzten Raten ist nicht gemessen.
* **„Mehr Daten am stärksten“:** verglichen mit den drei geprüften Posterior-Regeln und den geprüften Aufteilungen, bei m = 100 und 500. Eine **mit Kenntnis der Wahrheit**
  ausgesuchte feste Aufteilung derselben Datenmenge hob PGS(2) bei m = 100 um 4,9 Punkte, weniger als die Verdopplung der Daten auf m = 200 (von 80,8 auf 87,7 %). Die zwei
  Gewinne haben **verschiedene Basis:** +4,9 gepaart im Ersatzmodell auf 20 000 Datensätzen (81,2 → 86,1 %), die Verdopplung exakt auf je 4 000 Datensätzen. Ohne Wahrheit
  senkte die geprüfte Zuteilregel PGS(2).
* **Schaden:** Mehrkosten im Mittel 1,83 je Schicht (2,27 % der Bestkosten) bei m = 50 und 0,23 (0,29 %) bei m = 500. Schief: Bei m = 50 wählen 3,45 % der Datensätze eine Verteilung, die mindestens 29,72 (36,9 %) teurer ist
  als die beste, bei m = 100 noch 0,95 %, bei m = 200 noch 1 von 4 000.
* **Gegenlage ganz ohne Schaden:** In einem zweiten, selbst entworfenen Beispiel (nur Grenzwert, PCS) ist die Wahl immer richtig, wenn alle Varianten gleich auf den Schätzfehler reagieren (**per Bauart**).

## Modell

**Lkw-Abfertigung:** drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8, 8; Ankünfte λ = 18 Lkw je Stunde; je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde (exponentiell); eine Stufe beginnt nur, wenn dahinter ein freier, nicht vergebener Platz ist;
an der vollen Einfahrt wird abgewiesen; 8-Stunden-Schicht ab leerem Gate. 15 Verteilungen von 10 Arbeitskräften (je Stufe mindestens 2). Kosten je Schicht = Lkw-Stunden + 3 × abgewiesene Lkw. Die erwarteten Kosten sind **exakt** (instationäre Markov-Kette mit 1 053 Zuständen,
Uniformisierung): beste Verteilung (3,3,4) mit 80,488, dann (2,4,4) mit +0,111, (2,3,5) mit +3,231 und (3,4,3) mit +29,723. Die Anlage ist ein Prüfstand mit bekannter Wahrheit, kein Fall aus der Praxis.

* **Eingabemodell:** λ und die drei Raten aus je m Beobachtungen (Zeiten zwischen Ankünften bzw. Bediendauern), Schätzer m ÷ Summe der Zeiten. Ein **Datensatz** = ein Satz der vier Schätzwerte, für alle Verteilungen gleich.
* **Grenzwahl** (unendlich viele Läufe): die Verteilung mit den kleinsten exakten Kosten **unter den geschätzten Raten**; dafür braucht es keine Simulation.
* **PCS:** Wahrscheinlichkeit (hier Anteil über die Datensätze), die wahr beste zu wählen. **PGS(δ):** eine, die **weniger als δ** teurer ist (genau δ zählt nicht). **„Gut im geschätzten Modell“:** dieselbe Ungleichung mit den Kosten unter den geschätzten Raten.
* **Rechenrichtung:** Die Auswahlverfahren **maximieren** Erträge (Ertrag = minus Kosten, an einer Stelle gedreht: `ema_vehikel.ertrag`). Wahrheit und Anzeige sind in Kosten.
* **Zähleinheit:** Läufe über alle 15 Verteilungen summiert, sonst ausdrücklich „je Verteilung“; **Daten** = Beobachtungen je Quelle (zusammen 4·m).
* **Zweites Beispiel „Auftragsmix“** (nur Experiment 5): zehn Warteschlangen mit je einer Station (M/G/1), Ankunftsrate 1, drei Auftragsarten mit bekanntem Anteil je Variante und exponentieller Dauer mit wahrem Mittel 0,7; jede Variante ist in Wahrheit dieselbe Station
  (Durchlaufzeit 2,33) plus eine feste Zeit. Regler h mischt die Anteile: a = (1 − h)/3 + h·w (w gleichverteilt auf dem Simplex). Lage „ungünstig“: alle anderen um den Abstand schlechter; „gestreut“: eine um den Abstand, die übrigen um Abstand·(1 + 2·Exp(1)).
  Geschätzt werden λ und die drei Dauern aus je m Beobachtungen. Ist im Schätzmodell keine Station stabil, gilt: kleinste Auslastung, dann kleinste feste Zeit.
* **Zufall:** SplitMix64 mit getrennten Strömen je Zweck (`ema_rng.py`). Messung, Entwurfspunkte des Ersatzmodells und Auswahl der festen Aufteilung haben eigene Zufalls-Seeds (7101, 7102, 7103). Die Datensätze sind geschachtelt: Der Datensatz mit m
  Beobachtungen steckt in dem mit 2m. Die Formeln stehen im Expander 📐 der App.

## Methodik

* **Grenzwerte:** je m ∈ {50, 100, 200, 500, 1 000, 2 000} die exakten Kosten aller 15 Verteilungen auf 4 000 Datensätzen; **vorgerechnet**.
* **Echte Verfahren** (m = 100 und 500): frisch simulierte Schichten unter den geschätzten Raten jedes Datensatzes (jede Schicht mit eigenem Zufallsstrom). Gleich verteiltes Budget mit 10, 20, 50, 100 Läufen je Verteilung auf 2 000 Datensätzen,
  bei m = 500 zusätzlich 200, 500, 1 000 auf 1 000 Datensätzen; KN (Kim und Nelson, n0 = 20) mit δ_KN = 5 auf 2 000 und δ_KN = 2 auf 1 000 Datensätzen. KN im Mittel 1 314 und 1 465 Läufe (δ_KN = 5, m = 100 und 500) bzw. 4 339 und 5 270 (δ_KN = 2).
  KN ist hier **nicht abgestimmt**; die Verfahren werden nicht gegeneinander gewertet. **Vorgerechnet.**
* **„Sicher“** (nur gleich verteiltes Budget): Die gewählte liegt vor jeder der 14 anderen signifikant (einseitig, Bonferroni, 95 %, aus den Läufen).
* **Eine Quelle:** Nur eine Rate geschätzt, die anderen wahr. Die Kosten hängen dann nur an einer Zahl und kommen aus einer Tschebyschow-Interpolation (40 Stützstellen je Quelle), an 100 Probestellen gegen die exakte Kette geprüft (Abweichung höchstens 1,1·10⁻⁸ Kosteneinheiten). Für alle sechs m.
* **Posterior-Regeln** (Jeffreys-Prior, 1 000 Ziehungen je Datensatz, 4 000 Datensätze): häufigste Beste, kleinster Median, kleinstes 95-%-Quantil. **Zuteilregel** (m = 100, 500, 2 000; 20 000 Datensätze): Pilot m/2 je Quelle, Rest 2·m in 8 Schritten so verteilt, dass nach einer
  linearen Näherung (Delta-Methode) die Chance am kleinsten ist, eine um mehr als 2 teurere Verteilung vorn zu sehen; dazu dieselbe Regel mit den wahren Raten (Orakel) und die beste von 84 festen Aufteilungen in Zehnteln (**mit Wahrheit** ausgesucht, auf 10 000 getrennten Datensätzen).
* **Ersatzmodell (nur Erzeuger, nicht die App):** Für die Regeln und die Zuteilung wären exakte Ketten nicht bezahlbar. Je Verteilung ein Polynom vom Grad ≤ 8 in den ln-Raten, angepasst an 2 000 exakt gerechnete Entwurfspunkte. Gegen die exakte Grenzwahl **aller** 24 000 Messdatensätze (nicht im Entwurf):
  gleiche Wahl in 98,7 bis 99,5 % (je m), gleiches PGS(2)-Urteil in mindestens 99,2 % je m.
* **Zweites Beispiel:** 400 Instanzen × 2 000 Datensätze, **live** gerechnet.
* **Live in der App:** ein Datensatz (15 exakte Ketten), ein Auswahllauf auf frischen Schichten, das Verschieben einer Rate (Experiment 3) und das zweite Beispiel. Alles andere ist **vorgerechnet** (`data/ema_daten.json`, rund 0,2 MB; Erzeuger `tools/ema_make_data.py`, `--check`).

## Befunde (gemessen, keine Behauptungen)

Alle Anteile sind Anteile über die genannten Datensätze. Die Zahlen stehen in `tests/test_claims.py`.

**Grenzwerte** (unendlich viele Läufe, 4 000 Datensätze je m, exakt):

| m | PCS | PGS(2) | PGS(5) | mittlere Mehrkosten | Anteil mit mindestens 29,72 Mehrkosten |
|---|---|---|---|---|---|
| 50 | 39,4 % | 75,2 % | 96,5 % | 1,83 (2,27 %) | 3,45 % |
| 100 | 42,9 % | 80,8 % | 99,1 % | 0,91 (1,13 %) | 0,95 % |
| 200 | 45,6 % | 87,7 % | über 99,9 % | 0,45 (0,56 %) | 0,03 % |
| 500 | 49,3 % | 94,4 % | 100,0 % | 0,23 (0,29 %) | 0,00 % |
| 1 000 | 51,0 % | 98,0 % | 100,0 % | 0,12 (0,14 %) | 0,00 % |
| 2 000 | 53,3 % | 99,7 % | 100,0 % | 0,06 (0,07 %) | 0,00 % |

Die Standardfehler der Quoten liegen bei höchstens 0,8 Punkten, der mittleren Mehrkosten in Prozent bei höchstens 0,12 Prozentpunkten. „0,00 %“ heißt: bei keinem der 4 000 Datensätze. Bei m = 50 wählen 39,4 % der Datensätze die beste, 35,9 % (2,4,4), 21,3 % (2,3,5) und 3,2 % (3,4,3).

**Echte Verfahren** (PGS(2); in Klammern die Grenze auf denselben Datensätzen):

| Verfahren | m = 100 | m = 500 |
|---|---|---|
| gleich verteilt, 10 je Verteilung | 72,2 % (81,0 %) | 77,8 % (94,2 %) |
| gleich verteilt, 100 je Verteilung | 79,7 % (81,0 %) | 88,2 % (94,2 %) |
| gleich verteilt, 1 000 je Verteilung | nicht gemessen | 93,0 % (94,6 %) |
| KN, δ_KN = 5 | 79,8 % (81,0 %) | 92,0 % (94,2 %) |
| KN, δ_KN = 2 | 79,4 % (80,1 %) | 93,4 % (94,6 %) |

**Die Falle: sicher im falschen Modell** (δ = 2):

* Bei m = 500 und 1 000 Läufen je Verteilung liegt die Wahl im geschätzten Modell in 99,4 % weniger als 2 hinter der besten, gegen die Wahrheit nur in 93,0 %. KN mit δ_KN = 2: im Modell 99,9 % (m = 100) bzw. in allen 1 000 Datensätzen (m = 500), gegen die Wahrheit 79,4 % bzw. 93,4 %.
* **Gegenlage:** Bei wenig Läufen liegt es nicht immer so. Von den 15 vorgerechneten Zellen liegt die Quote im Modell bei 8 gesichert (mindestens 3 Standardfehler) **über** der wahren, bei 2 gesichert **darunter** (m = 500, 10 und 20 Läufe je Verteilung: 68,9 gegen 77,8 % bei 10),
  bei 5 ist kein Unterschied gesichert (darunter m = 100 mit 10 Läufen: 70,5 gegen 72,2 %). Bei δ = 5 sind es 2 über, 7 darunter und 6 ohne gesicherten Unterschied.
* **„Sicher“ und falsch:** Bei m = 100 und 100 Läufen je Verteilung sind 18,9 % aller Datensätze „sicher“, 8,7 % „sicher“ und nicht die wahre beste, 1,9 % „sicher“ und nicht weniger als 2 hinter der besten. Bei m = 500 mit 1 000 Läufen: 34,6 / 14,8 / 0,3 %.
  **Negativbefund:** In diesen beiden Zellen trifft das meiste „sicher und nicht die beste“ den fast gleich guten Zweiten (2,4,4).

**Welche Daten fehlen?** Ist nur **eine** Rate geschätzt, liegt PGS(2) bei der Laderampe bei 68,0 / 75,0 / 84,4 / 94,7 / 98,8 / 99,95 % (m = 50 … 2 000); λ, Einfahrt und Prüfung allein ergeben bei jedem m in allen 4 000 Datensätzen eine Wahl weniger als 2 hinter der besten.
**Die Einzelwerte sind keine Zerlegung der Lücke:** Bei m = 50, 100 und 200 ist die Laderampe allein geschätzt sogar **schlechter** als alle vier zusammen
(68,0 gegen 75,2 %, 75,0 gegen 80,8 %, 84,4 gegen 87,7 %); ab m = 500 liegt sie darüber. Eine Ursache dafür ist nicht gemessen.

**Dieselbe Datenmenge anders verteilen** (Änderung der PGS(2) gegen gleich verteilt, in Punkten, 20 000 Datensätze, gepaart):

| Aufteilung | m = 100 | m = 500 | m = 2 000 |
|---|---|---|---|
| Zuteilregel ohne Wahrheit | −1,3 | −0,7 | −0,2 |
| dieselbe Regel mit wahren Raten (Orakel) | +1,5 | +1,6 | +0,2 |
| beste feste Aufteilung, mit Wahrheit ausgesucht | +4,9 | +2,2 | +0,3 |

Die ausgesuchten festen Anteile (λ / Einfahrt / Prüfung / Laderampe in Zehnteln) sind 1/3/1/5, 1/2/2/5 und 1/1/4/4. Die Zuteilregel senkte außerdem die PCS bei m = 100 und 500 (um 5,4 / 2,9 Punkte); bei m = 2 000 ist der Unterschied (0,6 Punkte) nicht gesichert (weniger als
3 Standardfehler).

**Klüger entscheiden?** (Änderung gegen die eingesetzten Schätzwerte, in Punkten, 4 000 Datensätze, gepaart, Ersatzmodell; m = 50 / 100 / 500 / 2 000)

| Regel | PCS | PGS(2) |
|---|---|---|
| häufigste Beste im Posterior | +0,7 / +1,2 / +1,4 / +0,4 | +0,1 / −0,2 / −0,1 / 0,0 |
| kleinster Median | +3,6 / +2,3 / +0,9 / +0,4 | +2,3 / +1,1 / +0,1 / 0,0 |
| kleinstes 95-%-Quantil (anderes Ziel) | −10,7 / −13,2 / −16,7 / −16,9 | −5,2 / −5,9 / −4,0 / −0,6 |

**Vorsicht bei den PCS-Änderungen:** Die PCS unterscheidet zwei fast gleich teure Verteilungen, und bei ihr weicht das Ersatzmodell stärker ab als bei PGS(2). Mit
eingesetzten Schätzwerten liegt die exakte PCS bei m = 500 um 0,5 und bei m = 2 000 um 1,3 Punkte über der des Ersatzmodells (bei m = 50 und 100 weicht sie um
weniger als 0,2 Punkte ab; bei PGS(2) über alle sechs m um höchstens 0,15). Die PCS-Gewinne der Regeln „häufigste Beste“ und „kleinster Median“ bei m = 2 000 (je +0,4)
sind damit kleiner als diese Abweichung; ob sie exakt gerechnet ebenso ausfallen, ist nicht gemessen.

In allen 54 gemessenen Zellen (6 m × 3 Regeln × PCS, PGS(2), PGS(5)) hob keine Regel die Quote um 5 Punkte; der größte Gewinn war +3,6 Punkte. **Gegenlage zur Quantilregel:** Beim weiten Ziel PGS(5) half sie bei m = 50 und 100 um 0,6 und 0,3 Punkte.
Im zweiten Beispiel (6 Zellen zu 60 Instanzen, je 500 Datensätze und 500 Ziehungen, PCS) änderte „häufigste Beste“ die mittlere PCS um −1,5 bis +3,3 Punkte (einzelne Instanzen bis +12,6), „kleinster Median“ um −1,5 bis −0,3, die Quantilregel um −33,1 bis −10,6.
Die Quantilregel ist **nicht** das Verfahren von Fan, Hong und Zhang.

**Wann passiert es überhaupt?** (zweites Beispiel, 10 Varianten, 3 Auftragsarten, Abstand 5 %, ungünstigste Lage, Median der PCS über 400 Instanzen, Zufalls-Seed 1)

| h | 0 | 0,1 | 0,25 | 0,5 | 1 |
|---|---|---|---|---|---|
| m = 50 | 100,0 % | 75,2 % | 51,8 % | 35,9 % | 24,2 % |
| m = 500 | 100,0 % | 99,8 % | 91,0 % | 69,3 % | 46,9 % |

Bei h = 0,5 und m = 500 und Abstand 2 / 5 / 10 / 20 %: ungünstig 40,7 / 69,3 / 91,2 / 99,4 %, gestreut 54,8 / 82,6 / 97,0 / 99,9 %. Mit den Zufalls-Seeds 2 und 3 lagen diese Mediane höchstens 3 Punkte daneben. h = 0 ist in jeder Instanz genau 100 % (per Bauart, auch dort, wo im Schätzmodell keine Station stabil ist: bei m = 50 in 1,85 % der Paare aus Instanz und Datensatz bei h = 0),
obwohl der geschätzte Wert der besten bei m = 50 zwischen 1,40 und 7,69 liegt (5 bis 95 % der Datensätze mit stabiler Station; wahr 2,33).

## Befunde und Korrekturen gegenüber früheren Rechnungen

Vor dem Bau lagen Rechnungen mit anderen Zufallsgeneratoren vor. Alles wurde mit den Verfahren dieser Demo und SplitMix64 neu gerechnet. Die früheren Rechnungen
liegen nicht in diesem Repo: Alles, was unten mit „früher“ bezeichnet ist, ist hier **nicht nachprüfbar** und dient nur der Einordnung; nachprüfbar sind die neuen Werte.
Was anders herauskam:

* **Grenzwerte jetzt exakt auf je 4 000 Datensätzen** statt über ein Ersatzpolynom mit kleinen exakten Gegenproben: PGS(2) 75,2 % bei m = 50 (früher 75,0 % mit dem Polynom und 78,1 ± 1,6 % exakt auf 666 Datensätzen), 80,8 % bei m = 100 (früher 81,9 ± 1,1 %), 94,4 % bei m = 500 (früher 93,3 und 95,2 % in zwei Stichproben).
* **Anteile und Mehrkosten bei m = 50** sind jetzt exakt: 2,27 % mittlere Mehrkosten, 3,45 % der Datensätze mit mindestens 36,9 %.
* **Beim größten Aufwand** lag jede Reihe höchstens 2,4 (früher 2,2) Standardfehler unter der Grenze; neu ist die Feststellung, dass in der PCS zwei Zellen knapp darüber liegen.
* **„Bei wenig Läufen liegt es umgekehrt“** gilt jetzt nur bei m = 500 gesichert; bei m = 100 mit 10 Läufen ist kein Unterschied gesichert.
* **Aufteilungen:** alle jetzt gepaart (die feste Aufteilung früher ungepaart): Orakel +1,5 / +1,6 / +0,2 (früher +2,1 / +1,9 / +0,1), beste feste +4,9 / +2,2 / +0,3 (früher +4,6 / +2,6 / +0,2).
* **Eine Quelle** ist jetzt für alle sechs m gerechnet (früher nur m = 500).
* **Posterior-Regeln:** gleiche Richtung, Beträge leicht anders („kleinster Median“ bei m = 50: +3,6 / +2,3 Punkte in PCS / PGS(2), früher +3,5 / +2,4).

## Ehrliche Grenzen

* **Nur Parameterfehler.** Eine falsche Verteilungsform, abhängige oder zeitabhängige Eingaben sind nicht gemessen.
* **Nur eine Anlage mit 15 Verteilungen** und ihren Raten. Welche Quelle zählt, gilt für diese Anlage.
* **Endlich viele Läufe** nur bei m = 100 und 500; KN nur mit n0 = 20 (nicht abgestimmt); Rinott und NSGS unter geschätzten Raten nicht gemessen; gemeinsame Zufallszahlen unter Eingabeunsicherheit nicht gemessen.
* **Regeln und Zuteilung** hängen am Ersatzmodell (Abweichungen siehe Methodik). Geprüft sind **nur** diese drei Regeln und diese eine Zuteilregel; die beste feste Aufteilung kennt die Wahrheit und ist so nicht anwendbar.
* **Zweites Beispiel:** selbst entworfen, nur Grenzwert und PCS, kein Auswahlverfahren; seine Zahlen hängen am Zufalls-Seed.
* **Kein Intervall** über den Eingabefehler: Die Demo misst, wie oft er die Wahl ändert, und gibt einem Anwender für **seine** Daten keine Unsicherheitsangabe.

## Bewusst nicht umgesetzt

Falsche Verteilungsform; Konfidenzintervalle, die Simulations- und Eingabeunsicherheit umfassen (Xie, Nelson und Barton, arXiv 2011.04207, gelesen: Zusammenfassung und Abschnitte 1 und 2); die robuste Auswahl von Fan, Hong und Zhang (anderes Ziel, nicht gelesen);
gemeinsame Zufallszahlen; k = 36; weitere Zuteilregeln; gemeinsame Planung von Datenerhebung und Läufen.

## Einordnung

Song, Nelson und Hong („Input Uncertainty and Indifference-Zone Ranking & Selection“, Winter Simulation Conference 2015; gelesen in Teilen: Abschnitte 1 bis 3 und der Großteil von Abschnitt 4) zeigen unter starken Annahmen (gemischte Effekte, normal, gleiche Verzerrung):
Der gemeinsame Teil des Eingabefehlers kürzt sich in den Differenzen; reagieren die Varianten verschieden, kann die PCS auch mit unbegrenzt vielen Läufen unter 1 − α bleiben. Diese Demo prüft deren Modell nicht, sondern misst am eigenen Beispiel. KN in der Fassung von
Kim und Nelson, „Recent Advances in Ranking and Selection“, Winter Simulation Conference 2007. Verwandte Demos: [saa-demo](https://github.com/sebastian-hanisch/saa-demo) (Entscheidung aus einer Stichprobe von Szenarien: Sind die Szenarien selbst die Beobachtungen, sind mehr
Szenarien mehr Daten),
[stichprobenbaum-demo](https://github.com/sebastian-hanisch/stichprobenbaum-demo) und [kipp-schwelle-demo](https://github.com/sebastian-hanisch/kipp-schwelle-demo) (Entscheidung aus Stichprobe bzw. geschätztem Parameter, ohne Auswahlverfahren),
[output-analysis-demo](https://github.com/sebastian-hanisch/output-analysis-demo) (Unsicherheit **aus den Läufen**; ein Intervall daraus enthält den Eingabefehler nicht).

## Verifikation

* **202 Tests.** Kleine Einheiten an von Hand gerechneten Mini-Instanzen; die Handbeispiele (zwei Varianten mit einem geschätzten Parameter, Auftragsmix von Hand, eine verschobene Rate an der Anlage).
* **Orakel gegen die Definition** über unabhängige Rechenwege: die exakte Kette gegen eine eigene Generatormatrix mit Matrixexponential (scipy), die Grenzwahl gegen eine eigene Ereignissimulation (Sprungkette), die Pollaczek-Khinchine-Formel gegen die Lindley-Rekursion und M/M/1,
  die Trefferquote eines linearen Zwei-Varianten-Falls gegen die geschlossene Formel, Schätzer und Posterior gegen die Gammaverteilung, Regeln, Zuteilziel, „sicher“ und Budget gegen naive Schleifen; die Schichtsimulation stimmt Schicht für Schicht mit der kopierten Einzelschleife überein (relative Toleranz 10⁻¹²).
* **Vorgerechnete Zahlen:** Prüfsumme, Form und eine neu gerechnete Teilmenge (Tests); die größere Teilmenge prüft `python tools/ema_make_data.py --check`.
* Verdikt-Zweige und Schwellen, Presets, Permalink, Layout, AppTest (jeder Button, Reglerränder), README-Zahlen, kopierte Module.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App: ein Datensatz, fünf Experimente, Grenzen, Formeln |
| `ema_daten.py` | Eingabemodell: Datensätze mit je m Beobachtungen, Schätzer |
| `ema_kette.py` | exakte Schichtkosten vieler Ratensätze auf einmal (Uniformisierung im Block) |
| `ema_vehikel.py` | Kopie aus auswahlzusage-demo: Anlage, exakte Kette, Referenzsimulation |
| `ema_schichten.py` | frische Schichten unter geschätzten Raten; Beobachtungsquellen für die Verfahren |
| `ema_auswahl.py` | Grenzwahl, gute Wahl, gleich verteiltes Budget, „sicher“ |
| `ema_kn.py`, `ema_rinott.py`, `ema_quellen.py`, `ema_konstanten.py`, `ema_format.py` | Kopien aus auswahlzusage-demo (KN und seine Hilfen, Zahlenformat) |
| `ema_rng.py` | SplitMix64 (Vorlage) mit vektorisierter Fassung (Kopie) |
| `ema_family.py` | zweites Beispiel „Auftragsmix“ |
| `ema_ergebnisse.py` | vorgerechnete Zahlen laden und auszählen |
| `ema_evaluation.py` | Rechnungen der App und die Verdikte |
| `ema_visualization.py`, `ema_presets.py`, `ema_constants.py`, `ema_layout.py`, `ema_pdf_export.py` | Diagramme, Presets und Permalink, Einstellungen, fester Kopf, PDF |
| `modul_frisch.py` | Kopie aus taktik-muster-demo: Hilfsmodule nach einem Update neu laden |
| `tools/ema_make_data.py`, `tools/ema_meta.py`, `tools/ema_regeln.py` | Erzeuger der vorgerechneten Dateien, Ersatzmodell, Posterior-Regeln und Zuteilung |
| `data/ema_daten.json`, `data/ema_meta.npz` | vorgerechnete Zahlen und Koeffizienten des Ersatzmodells |
| `tests/` | Tests (siehe Verifikation) |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die vorgerechneten Dateien neu erzeugen (in Teilen): `python tools/ema_make_data.py rechne --budget 420`, so oft bis nichts offen ist, dann `python tools/ema_make_data.py bau`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
