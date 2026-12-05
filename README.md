# Fallstudie: Psychische Gesundheit in technologiebezogenen Berufen

## Projektbeschreibung

Dieses Projekt untersucht die psychische Gesundheit in technologiebezogenen Berufen mithilfe von Methoden des Unsupervised Learning und Feature Engineering. Ziel ist die Identifikation von Gruppen mit ähnlichen Antwortmustern, um daraus Handlungsempfehlungen für das betriebliche Gesundheitsmanagement und gezielte Präventionsmaßnahmen abzuleiten.

## Datengrundlage

OSMI Mental Health in Tech Survey 2016

Quelle: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016

## Methodisches Vorgehen

- Explorative Datenanalyse und deskriptive Visualisierungen
- Datenbereinigung und Prüfung unplausibler Altersangaben
- Eingrenzung der Stichprobe auf nicht selbstständig Beschäftigte
- Merkmalsauswahl und Behandlung fehlender Werte
- One-Hot-Encoding kategorialer Merkmale
- Hauptkomponentenanalyse (PCA) zur Dimensionsreduktion
- K-Means-Clustering
- Modellvergleich anhand von Inertia und Silhouettenkoeffizient
- Visualisierung und Interpretation der Clusterprofile
- Stabilitätsanalyse mittels Adjusted Rand Index (ARI)
- Sensitivitätsanalyse anhand eines Alternativmodells ohne ausgewählte personenbezogene Gesundheitsmerkmale und ohne PCA

## Technische Voraussetzungen

- Python 3.10
- pandas
- numpy
- scikit-learn
- matplotlib

Die verwendeten Bibliotheksversionen sind in der Datei requirements.txt dokumentiert.

## Ausführung

1. Den Datensatz über die angegebene Quelle herunterladen.
2. Die Datei mental-heath-in-tech-2016_20161114.csv im selben Ordner wie analyse.py speichern.
3. Die benötigten Bibliotheken installieren:

`pip install -r requirements.txt`

4. Das Python-Skript ausführen:

`python analyse.py`

## Projektstruktur

- analyse.py – Python-Skript zur Durchführung der Analyse
- requirements.txt – Verwendete Bibliotheken und Versionsnummern
- README.md – Projektbeschreibung und Ausführungsanleitung
- ergebnisse/ – Abbildungen und Ergebnistabellen

## Abbildungen und Ergebnistabellen

Der Ordner ergebnisse enthält acht Abbildungen und fünf Ergebnistabellen.

**Abbildungen:**

- Abbildung 1: Aktuelle psychische Erkrankungen
- Abbildung 2: Erwartete negative Konsequenzen einer Offenlegung
- Abbildung 3: Betriebliche Unterstützung zur psychischen Gesundheit
- Abbildung 4: Kumulierte erklärte Varianz der Hauptkomponentenanalyse
- Abbildung 5: Silhouettenanalyse
- Abbildung 6: Elbow-Methode
- Abbildung 7: Visualisierung der K-Means-Cluster
- Abbildung 8: Vergleich ausgewählter Clustermerkmale

**Ergebnistabellen:**

- clusterprofile.csv
- modellvergleich.csv
- pca_ergebnisse.csv
- sensitivitaetsanalyse.csv
- stabilitaetsanalyse.csv

## Zentrale Ergebnisse

- Ursprünglicher Datensatz: 1.433 Beobachtungen und 63 Merkmale
- Bereinigter Datensatz: 1.142 Beobachtungen und 18 Merkmale
- Kodierter Datensatz: 1.142 Beobachtungen und 65 Merkmale
- Hauptmodell: PCA mit 22 Hauptkomponenten und K-Means mit zwei Clustern
- Kumulierte erklärte Varianz: 80,18 %
- Cluster 0: 660 Beobachtungen
- Cluster 1: 482 Beobachtungen
- Silhouettenkoeffizient: 0,1181
- Mittlerer ARI der Stabilitätsanalyse: 0,9993

## Kritische Einordnung

Die Clusterlösung zeigt eine hohe Stabilität gegenüber den untersuchten Zufallsinitialisierungen, jedoch eine geringe Trennschärfe. Die Ergebnisse sind daher explorativ zu interpretieren.

Die Sensitivitätsanalyse untersucht eine alternative Merkmals- und Modellkonfiguration. Da sowohl ausgewählte Gesundheitsmerkmale ausgeschlossen werden als auch auf die PCA verzichtet wird, können Veränderungen der Clusterstruktur nicht ausschließlich auf die entfernten Merkmale zurückgeführt werden.

Die Aussagekraft der Ergebnisse ist zudem durch den Erhebungszeitpunkt, mögliche Verzerrungen der Stichprobe und den Charakter der selbstberichteten Umfragedaten begrenzt.

## Datenschutz und Ethik

Die Analyse dient der Identifikation übergreifender Antwortmuster und nicht der individuellen Bewertung oder medizinischen Diagnose einzelner Beschäftigter.

Die Ergebnisse sollen ausschließlich zur Entwicklung unterstützender und präventiver Maßnahmen verwendet werden. Eine Verwendung zur Überwachung, Stigmatisierung oder Benachteiligung von Beschäftigten ist nicht vorgesehen.

Die ursprünglichen Befragungsdaten und individuellen Clusterzuordnungen werden in diesem Repository nicht bereitgestellt.
