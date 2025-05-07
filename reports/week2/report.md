# Woche 2: Nochmal Daten anschauen, zielorientierter

## Ziele aus dem Contest zusammengefasst

#### Task 1

    - Wechselwirkungen der Parameter global erfassen

    - Übersicht über Materialkandidaten entwickeln
    -> Dimreduktion, Korrelation EIN und AUS, Sensitivität EIN und AUS
    
    Explorative Visualisierung: Vergleich und Erkunden Materialkandidaten hinsichtlich Mikrostruktur-Zusammensetzungseigenschaften

#### Task 2:

    Entwicklung und Anwendung interaktiver, explorativer Werkzeuge zur visuellen Steuerung des Optimierungsprozesses.

    Tools, die das Verständnis für die Ausrichtung und Entscheidungswege der Optimierung fördern.
    Forschungsschwerpunkte: Analyse der Sensitivität der Eingabedaten gegenüber Ausgabedaten, Untersuchung von Stabilität und Volatilität verschiedener Ergebnisbereiche in Bezug auf ihre Eingaben

## Revisit Reduktion

### AE Latent Space Matrix mit Attributsfärbung

AE Embedding aller Outputparameter
![alt text](../../project/out/autoencoder_plots/Embedding_2D_ALL.png)
Output Matrizen 
8D AE+PCA -> 2D
![alt text](image.png) 
3D AE
![alt text](../../project/out/autoencoder_plots/all_properties_matrix_3dlatent.png)

### Evaluation mit vollständigerer Methodik

    Trustworthiness               :   | Fraction of local neighborhoods in original space preserved in the embedding (1=perfect).
    Continuity                    :   | Fraction of neighborhoods in the embedding that exist in original space (1=perfect).
    KNN Preservation              :   | Average fraction of nearest neighbors preserved between the spaces (1=all preserved).
    Distance correlation          :   | Pearson correlation between all pairwise distances (1=perfect global structure preservation).
    Spearman distance correlation :   | Spearman (rank-based) correlation between pairwise distances (robust to scaling).
    Reconstruction MSE            :   | Mean squared error between original and reconstructed data (lower is better).
    Reconstruction R^2            :   | Coefficient of determination for reconstruction (1 is perfect).


![alt text](image-1.png)
![alt text](image-2.png)
### UMAP Clustering mit mehr Parametern
folgt, gab teilweise CLusterbildung aber Performanceprobleme
## Sensitivitätsanalyse

### Normierte Mutual Information (NMI)

- verschiedene Mlichkeiten der Normierung


Arithmetisches Mittel:
    
    MI(X,Y)/0.5(H(X)+H(Y))
+: proportion der durchschnittlichen Unsicherheit erklärt

Geometrisches Mittel:
    
    MI(X,Y)/sqrt(H(X)H(Y))
+: Skalierungsinvariante Überlappung
Joint Entropy:
    
    MI(X,Y)/H(H,Y)
Proportion der gemeinsamen Entropie erklärt

Min und Max Entropy:
    
    MI(X,Y)/min(H(X),H(Y))

1 nur, wenn komplett erklärt durch andere variable


Interpretation:
0 -> independent
<<1 -> schwacher Zusammenhang
0.4-0.6 -> Mittelstarker Zusammenhang
approx. 1: Starker Zusammenhang, kausaler Zusammenhang (oder statistisches Artefakt!)

### Volatilität

Mit Binning der Parameter: Aufteilung in Regionen um diskrete Regionen zu haben, dann kann man Informationstheoretische Funktionen anwenden

Hier: wir benutzen Binning um bedingte Gruppen zu schaffen!

Methode: Aufteilung der Eingangsparameter in Bins und Standardabweichng der Ausgangswerte berechnen (über Label der Bins die mit den Output Daten verbunden sind (durch die Zeile)) -> Damit ein Standardabweichungswert per Bin
Durchschnitt als durchschnittliche bedingte Volatilität

"Wie stark streut die Output-Variable typischerweise, wenn man die Input-Variable kennt und nach Wertebereichen aufteilt?"
Interpretation: kleiner Wert: Output gut vorhersehbar, großer Wert: Output hat viel Streuung

Plots:
(Zuerst HTML Matrix zeigen!)

![alt text](image-3.png)



Stress, kombination mehrerer EIngabeparameter

Sensitivitätsbins wo man einzelne variablen zusammen varriiert? gleich wie sens von 2 zusammen!
wir koennen alle kombinationen nehmen: 111111 = 2^6 = 64 Kombinationen 
Oder auch bins:

zusammenbringen: listen mit radarbuttons fuer kandidatensuche, markierungen an Inputplot in welche Richting sensitiv, positiv, negativ, wie volatil