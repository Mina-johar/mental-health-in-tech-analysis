# Fallstudie: Psychische Gesundheit in technologiebezogenen Berufen
# Unsupervised Learning und Feature Engineering

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score


# 1. Datensatz einlesen

ordner = Path(__file__).resolve().parent

dateiname = "mental-heath-in-tech-2016_20161114.csv"
dateipfad = ordner / dateiname

if not dateipfad.exists():
    dateipfad = Path.home() / "Downloads" / dateiname

df = pd.read_csv(dateipfad)

print("Originaldatensatz:", df.shape)
print("Vollstaendige Duplikate:", df.duplicated().sum())


# 2. Datenbereinigung und Feature Selection

merkmale = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
            14, 15, 40, 41, 47, 52, 53, 54]

auswahl = (
    (df.iloc[:, 0] == 0)
    & df.iloc[:, 55].between(18, 75)
)

df_features = df.loc[
    auswahl, df.columns[merkmale]
].copy()

print("Fehlende Werte:")
print(df_features.isna().sum())

df_features = df_features.fillna("Missing")

print("Bereinigter Datensatz:", df_features.shape)


# 3. One-Hot-Encoding

df_encoded = pd.get_dummies(
    df_features.astype(str), dtype=int
)

print("Kodierter Datensatz:", df_encoded.shape)


# 4. Hauptkomponentenanalyse

pca = PCA()
X_pca = pca.fit_transform(df_encoded)

kumuliert = np.cumsum(pca.explained_variance_ratio_)

n_80 = np.searchsorted(kumuliert, 0.80) + 1
n_90 = np.searchsorted(kumuliert, 0.90) + 1

X_80 = X_pca[:, :n_80]
X_90 = X_pca[:, :n_90]

print("Komponenten PCA 80%:", n_80)
print("Komponenten PCA 90%:", n_90)

print("Erklaerte Varianz 80%:", kumuliert[n_80 - 1])
print("Erklaerte Varianz 90%:", kumuliert[n_90 - 1])


# 5. Vergleich der Modellvarianten

varianten = {
    "Original": df_encoded,
    "PCA 80%": X_80,
    "PCA 90%": X_90
}

ergebnisse = []

for name, X in varianten.items():
    for k in range(2, 11):
        modell = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = modell.fit_predict(X)

        ergebnisse.append({
            "Variante": name,
            "k": k,
            "Inertia": modell.inertia_,
            "Silhouette": silhouette_score(X, labels)
        })

df_ergebnisse = pd.DataFrame(ergebnisse)

print(df_ergebnisse.to_string(index=False))


# 6. Finales K-Means-Modell

modell_final = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=20
)

cluster_labels = modell_final.fit_predict(X_80)

print("Clusterverteilung:")
print(pd.Series(cluster_labels).value_counts().sort_index())

print("Silhouette Hauptmodell:",
      silhouette_score(X_80, cluster_labels))


# 7. Stabilitaetsanalyse

startwerte = [0, 1, 10, 42, 100]

stabilitaet = [
    adjusted_rand_score(
        cluster_labels,
        KMeans(
            n_clusters=2,
            random_state=s,
            n_init=20
        ).fit_predict(X_80)
    )
    for s in startwerte
]

df_stabilitaet = pd.DataFrame({
    "Random State": startwerte,
    "ARI": stabilitaet
})

print(df_stabilitaet)
print("Mittlerer ARI:", np.mean(stabilitaet))


# 8. Sensitivitaetsanalyse ohne Gesundheitsmerkmale

df_hr = df_features.drop(
    columns=df.columns[[47, 52, 53, 54]]
)

X_hr = pd.get_dummies(
    df_hr.astype(str), dtype=int
)

labels_hr = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=20
).fit_predict(X_hr)

print("Silhouette Alternativmodell:",
      silhouette_score(X_hr, labels_hr))

print("ARI zum Hauptmodell:",
      adjusted_rand_score(cluster_labels, labels_hr))


# 9. Lokale Reproduzierbarkeitspruefung

referenzpfad = ordner / "referenz_cluster.csv"

if referenzpfad.exists():
    referenz = pd.read_csv(referenzpfad, index_col=0)

    aktuell = pd.Series(
        cluster_labels,
        index=df_features.index
    )

    if referenz.index.equals(aktuell.index):
        ari = adjusted_rand_score(
            referenz["Cluster"], aktuell
        )
        print("Reproduzierbarkeit ARI:", ari)
    else:
        print("Warnung: Abweichende Zeilenindizes.")

print("Analyse abgeschlossen.")

# 10. Ergebnistabellen automatisch speichern

ausgabe = ordner / "ergebnisse"
ausgabe.mkdir(exist_ok=True)

df_ergebnisse.to_csv(
    ausgabe / "modellvergleich.csv", index=False
)

df_stabilitaet.to_csv(
    ausgabe / "stabilitaetsanalyse.csv", index=False
)

df_pca = pd.DataFrame({
    "Komponente": np.arange(1, len(pca.explained_variance_ratio_) + 1),
    "Erklaerte Varianz": pca.explained_variance_ratio_,
    "Kumulierte Varianz": np.cumsum(pca.explained_variance_ratio_)
})

df_pca.to_csv(
    ausgabe / "pca_ergebnisse.csv", index=False
)

profile = df_encoded.groupby(cluster_labels).mean() * 100

profile.to_csv(
    ausgabe / "clusterprofile.csv"
)

df_sensitivitaet = pd.DataFrame({
    "Modell": ["Hauptmodell", "Alternativmodell"],
    "Merkmale": [df_features.shape[1], df_hr.shape[1]],
    "Silhouette": [
        silhouette_score(X_80, cluster_labels),
        silhouette_score(X_hr, labels_hr)
    ],
    "ARI_zum_Hauptmodell": [
        1.0,
        adjusted_rand_score(cluster_labels, labels_hr)
    ]
})

df_sensitivitaet.to_csv(
    ausgabe / "sensitivitaetsanalyse.csv", index=False
)

print("Ergebnistabellen gespeichert.")

# 11. Abbildungen automatisch erstellen

n = len(df_features)
n_text = f"{n:,}".replace(",", ".")

def anteil(spalte, antwort):
    return (df_features[df.columns[spalte]].astype(str)
            == str(antwort)).mean() * 100

def speichern(nummer):
    plt.tight_layout()
    plt.savefig(
        ausgabe / f"abbildung_{nummer}.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()

def beschriften(balken):
    for b in balken:
        h = b.get_height()
        plt.text(
            b.get_x() + b.get_width() / 2,
            h + 1,
            f"{h:.2f}%".replace(".", ","),
            ha="center"
        )


# Abbildung 1: Psychische Erkrankungen

plt.figure(figsize=(8, 5))

werte = [anteil(47, a) for a in ["Yes", "No", "Maybe"]]

balken = plt.bar(["Ja", "Nein", "Vielleicht"], werte)
beschriften(balken)

plt.title(
    f"Aktuelle psychische Erkrankungen laut Selbstauskunft\n(n = {n_text})"
)
plt.xlabel("Selbsteinschaetzung")
plt.ylabel("Anteil der Befragten (%)")
plt.ylim(0, 100)

speichern(1)


# Abbildung 2: Negative Konsequenzen

plt.figure(figsize=(9, 6))

x = np.arange(3)
antworten = ["Yes", "Maybe", "No"]

b1 = plt.bar(
    x - 0.18,
    [anteil(10, a) for a in antworten],
    width=0.36,
    label="Psychische Gesundheit"
)

b2 = plt.bar(
    x + 0.18,
    [anteil(11, a) for a in antworten],
    width=0.36,
    label="Koerperliche Gesundheit"
)

beschriften(b1)
beschriften(b2)

plt.xticks(x, ["Ja", "Vielleicht", "Nein"])
plt.ylabel("Anteil der Befragten (%)")
plt.title(
    f"Erwartete negative Konsequenzen bei Offenlegung\n"
    f"gegenueber dem Arbeitgeber (n = {n_text})"
)
plt.ylim(0, 100)
plt.legend()

speichern(2)


# Abbildung 3: Betriebliche Unterstuetzung

plt.figure(figsize=(10, 5))

fragen = [4, 6, 7]

namen = [
    "Gesundheitsleistungen",
    "Offizielle Kommunikation",
    "Informations- und Hilfsangebote"
]

kategorien = [
    ("Yes", "Ja", "tab:blue"),
    ("No", "Nein", "tab:orange"),
    ("I don't know", "Weiss nicht", "lightgray"),
    ("Not eligible for coverage / N/A",
     "Nicht anspruchsberechtigt / N/A", "gray")
]

links = np.zeros(3)

for antwort, label, farbe in kategorien:
    werte = np.array([
        anteil(s, antwort) for s in fragen
    ])

    plt.barh(
        namen, werte, left=links,
        label=label, color=farbe
    )

    for i, w in enumerate(werte):
        if w >= 3:
            plt.text(
                links[i] + w / 2, i,
                f"{w:.2f}%".replace(".", ","),
                ha="center", va="center",
                fontsize=8
            )

    links += werte

plt.xlim(0, 100)
plt.xlabel("Anteil der Befragten (%)")
plt.title(
    f"Betriebliche Unterstuetzung zur psychischen Gesundheit\n(n = {n_text})"
)
plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2
)

speichern(3)


# Abbildung 4: Erklaerte Varianz der PCA

plt.figure(figsize=(9, 5))

plt.plot(
    np.arange(1, len(kumuliert) + 1),
    kumuliert * 100
)

plt.axhline(80, linestyle="--", color="tab:orange",
            label="80 % erklaerte Varianz")

plt.axhline(90, linestyle="--", color="tab:green",
            label="90 % erklaerte Varianz")

plt.axvline(n_80, linestyle=":", color="tab:orange")
plt.axvline(n_90, linestyle=":", color="tab:green")

plt.xlabel("Anzahl der Hauptkomponenten")
plt.ylabel("Kumulierte erklaerte Varianz (%)")
plt.title(
    "Kumulierte erklaerte Varianz der Hauptkomponentenanalyse"
)
plt.ylim(0, 105)
plt.legend()
plt.grid(alpha=0.2)

speichern(4)


# Abbildungen 5 und 6: Modellvergleich

for nummer, kennzahl, titel in [
    (5, "Silhouette",
     "Silhouettenanalyse zur Bestimmung der Clusteranzahl"),
    (6, "Inertia",
     "Elbow-Methode zur Bestimmung der Clusteranzahl")
]:

    plt.figure(figsize=(9, 5))

    for variante in varianten:
        teil = df_ergebnisse[
            df_ergebnisse["Variante"] == variante
        ]

        label = (
            "Ohne PCA"
            if variante == "Original"
            else variante
        )

        plt.plot(
            teil["k"], teil[kennzahl],
            marker="o", label=label
        )

    plt.xlabel("Anzahl der Cluster (k)")
    plt.ylabel(kennzahl)
    plt.title(titel)
    plt.xticks(range(2, 11))
    plt.legend()
    plt.grid(alpha=0.2)

    speichern(nummer)


# Abbildung 7: Visualisierung der Cluster

plt.figure(figsize=(9, 6))

for c in [0, 1]:
    maske = cluster_labels == c

    plt.scatter(
        X_80[maske, 0],
        X_80[maske, 1],
        s=12, alpha=0.5,
        label=f"Cluster {c} (n = {maske.sum()})"
    )

plt.scatter(
    modell_final.cluster_centers_[:, 0],
    modell_final.cluster_centers_[:, 1],
    marker="X", s=100, color="black",
    label="Clusterzentren"
)

plt.xlabel(
    f"Hauptkomponente 1 "
    f"({pca.explained_variance_ratio_[0]*100:.2f} %)"
)

plt.ylabel(
    f"Hauptkomponente 2 "
    f"({pca.explained_variance_ratio_[1]*100:.2f} %)"
)

plt.title(
    f"Visualisierung der K-Means-Cluster\n(n = {n_text})"
)

plt.legend()

speichern(7)


# Abbildung 8: Vergleich der Clusterprofile

ausgewaehlt = [
    (52, "1", "Professionelle Hilfe gesucht"),
    (47, "Yes", "Aktuelle psychische Erkrankung"),
    (54, "Often",
     "Haeufige Arbeitsbeeintraechtigung ohne wirksame Behandlung"),
    (5, "Yes", "Kenntnis der Versorgungsangebote"),
    (4, "Yes", "Betriebliche Gesundheitsleistungen vorhanden"),
    (40, "Maybe", "Unsicherheit bezueglich Karrierefolgen")
]

plt.figure(figsize=(12, 7))

y = np.arange(len(ausgewaehlt))

for c in [0, 1]:

    werte = [
        profile.loc[c, f"{df.columns[s]}_{a}"]
        for s, a, name in ausgewaehlt
    ]

    balken = plt.barh(
        y + (c - 0.5) * 0.3,
        werte,
        height=0.3,
        label=f"Cluster {c} (n = {(cluster_labels == c).sum()})"
    )

    for b in balken:
        w = b.get_width()

        plt.text(
            w + 0.5,
            b.get_y() + b.get_height() / 2,
            f"{w:.2f}%".replace(".", ","),
            va="center", fontsize=8
        )

plt.yticks(y, [name for s, a, name in ausgewaehlt])
plt.gca().invert_yaxis()
plt.xlim(0, 100)
plt.xlabel("Anteil innerhalb des jeweiligen Clusters (%)")

plt.title(
    f"Vergleich ausgewaehlter Merkmale der K-Means-Cluster\n(n = {n_text})"
)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2
)

speichern(8)

print("Alle acht Abbildungen gespeichert.")
print("Gesamte Analyse erfolgreich abgeschlossen.")