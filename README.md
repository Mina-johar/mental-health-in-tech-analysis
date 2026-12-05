\# Fallstudie: Psychische Gesundheit in technologiebezogenen Berufen



\## Projektbeschreibung



Dieses Projekt untersucht psychische Gesundheit in technologiebezogenen Berufen mithilfe von Methoden des Unsupervised Learning und Feature Engineering. Ziel ist die Identifikation von Gruppen mit ähnlichen Antwortmustern, um daraus Handlungsempfehlungen für das betriebliche Gesundheitsmanagement abzuleiten.



\## Datengrundlage



OSMI Mental Health in Tech Survey 2016



Quelle:

https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016



\## Methodisches Vorgehen



\- Explorative Datenanalyse

\- Datenbereinigung und Merkmalsauswahl

\- One-Hot-Encoding kategorialer Merkmale

\- Hauptkomponentenanalyse (PCA)

\- K-Means-Clustering

\- Modellvergleich anhand von Inertia und Silhouettenkoeffizient

\- Stabilitätsanalyse mittels Adjusted Rand Index (ARI)

\- Sensitivitätsanalyse ohne ausgewählte personenbezogene Gesundheitsmerkmale



\## Technische Voraussetzungen



\- Python 3.10

\- pandas

\- numpy

\- scikit-learn

\- matplotlib



Die verwendeten Bibliotheksversionen sind in der Datei requirements.txt dokumentiert.



\## Ausführung



1\. Den Datensatz über die angegebene Quelle herunterladen.

2\. Die Datei mental-heath-in-tech-2016\_20161114.csv im selben Ordner wie analyse.py speichern.

3\. Die benötigten Bibliotheken installieren:



&#x20;  pip install -r requirements.txt



4\. Das Python-Skript ausführen:



&#x20;  python analyse.py



\## Zentrale Ergebnisse



\- Ursprünglicher Datensatz: 1.433 Beobachtungen und 63 Merkmale

\- Bereinigter Datensatz: 1.142 Beobachtungen und 18 Merkmale

\- Kodierter Datensatz: 65 Merkmale

\- Hauptmodell: PCA mit 22 Hauptkomponenten und K-Means mit zwei Clustern

\- Erklärte Varianz: 80,18 %

\- Cluster 0: 660 Beobachtungen

\- Cluster 1: 482 Beobachtungen

\- Silhouettenkoeffizient: 0,1181

\- Mittlerer ARI der Stabilitätsanalyse: 0,9993



Die Clusterlösung zeigt eine hohe Stabilität gegenüber den untersuchten Zufallsinitialisierungen, jedoch eine geringe Trennschärfe. Die Ergebnisse sind daher explorativ zu interpretieren.



\## Datenschutz und Ethik



Die Analyse dient der Identifikation übergreifender Antwortmuster und nicht der individuellen Bewertung oder medizinischen Diagnose einzelner Beschäftigter. Die Ergebnisse sollen ausschließlich zur Entwicklung unterstützender und präventiver Maßnahmen verwendet werden.

