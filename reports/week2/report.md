# Woche 2: Nochmal Daten anschauen, zielorientierter

## RadViz

### Main Changes
* created own RadViz implementation to add desired features that were missing in libraries
* enhanced performance drastically by optimizing projection of datapoints into RadViz space
    - will possibly help when using interactive elements

### Color encoding of datapoints
* added color encoding of datapoints based on a selected feature
* this provides deeper insights into the properties of the projected datapoints

For example, this is the RadViz diagram for the input parameters from last week (pretty useless):
![](radviz_input.png)

But when using color encoded points (here for example, based on hardness), we get some valuable insights.
In this case we obtain an overview of how the input parameters impact a specific feature (here: hardness):

![](radviz_input_hardness.png)

The observation from above can also be confirmed using a correlation matrix:
![](corr_input_hardness.png)

### Algorithmically optimized feature arrangement

#### Basic approach

There are various algorithmic approaches to optimize feature arrangement in a RadViz diagrams.
This is useful, because the order of the features in a RadViz diagram has a huge impact of the quality of the visualization (good clusters etc.).

Our first idea:
* goal: want to have strongly correlated features adjacent in the RadViz diagram
* interpret the feature points in the RadViz diagram as nodes of a complete graph
* use edge weights based on the feature correlations (here: Pearson)
* exact formula: <code>weight = 1 - correlation</code>
* solve the Travelling salesman problem
* this yields an "optimal" circular route visiting all nodes (features) exactly once
* with the above formular the total correlation on this route is maximized
* route = RadViz order for the features

#### Unoptimized order
![](composition.png)

#### Manually optimized order
![](composition_order-manual.png)

#### Order optimized with TSP heuristics
![](composition_order-algorithm.png)

### Additional demos

#### Composition vs. Hardness

![](composition_hardness.png)
![](corr_composition_hardness.png)

#### Properties vs. Si content

![](properties_si.png)
![](properties_si_optimized.png)
![](corr_properties_si.png)

#### Properties vs. KS1295 scrap input
![](properties_ks1295.png)
![](corr_properties_ks1295.png)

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

## Clustering improvements

I improved the already existing clustering algorithm (K-Means) and added 2 more (DBSCAN and random sample). The DBSCAN clusters have not been computed yet.

I also started comparing the different results.

## Other improvements
I improved the project structure, to utilize the new data.

## K-Means 50

===== DATAFRAME ANALYSE =====
Anzahl der Datenpunkte: 50
Anzahl der Dimensionen: 67

--- Varianz ---
Durchschnittliche Varianz über alle Features: 10119900336.4254
Varianz pro Feature:
  KS1295[%]: 257.1996
  6082[%]: 141.0633
  2024[%]: 185.0189
  bat-box[%]: 505.1226
  3003[%]: 174.3111
  4032[%]: 249.6077
  Al: 11.9390
  Si: 7.3410
  Cu: 0.4096
  Ni: 0.1511
  Mg: 0.0162
  Mn: 0.0249
  Fe: 0.0063
  Cr: 0.0002
  Ti: 0.0002
  Zr: 0.0000
  V: 0.0001
  Zn: 0.0023
  Vf_FCC_A1: 19.1603
  Vf_DIAMOND_A4: 5.8164
  Vf_AL15SI2M4: 0.3763
  Vf_AL3X: 0.0000
  Vf_AL6MN: 0.0779
  Vf_AL3NI2: 0.2364
  Vf_AL3NI_D011: 0.3717
  Vf_AL7CU4NI: 0.1499
  Vf_AL2CU_C16: 0.0347
  Vf_Q_ALCUMGSI: 0.0260
  Vf_AL7CU2FE: 0.0000
  Vf_MG2SI_C1: 0.0155
  Vf_AL9FE2SI2: 0.0766
  Vf_AL18FE2MG7SI10: 0.0104
  eut. frac.[%]: 385.7434
  eut. T (Â°C): 562.1084
  T_FCC_A1: 439.9352
  T_DIAMOND_A4: 4774.3388
  T_AL15SI2M4: 127.6939
  T_AL6MN: 5569.4193
  T_AL3NI2: 425.4011
  T_AL3NI_D011: 18348.2986
  T_AL7CU4NI: 3706.2588
  T_AL2CU_C16: 3631.9879
  T_Q_ALCUMGSI: 2435.5361
  T_AL7CU2FE: 759.1566
  T_MG2SI_C1: 1909.5503
  T_AL9FE2SI2: 8515.0708
  T_AL18FE2MG7SI10: 893.3198
  T(liqu): 51.5200
  T(sol): 15.9711
  delta_T: 78.2548
  delta_T_FCC: 9041922402.3755
  delta_T_Al15Si2M4: 148.9474
  delta_T_Si: 4696.4504
  CSC: 0.0075
  YS(MPa): 2657.6834
  hardness(Vickers): 249.8635
  CTEvol(1/K)(20.0-300.0Â°C): 0.0000
  Density(g/cm3): 0.0002
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 668991338106.1224
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 0.0115
  Therm.conductivity(W/(mK)): 90.9094
  Therm. diffusivity(m2/s): 0.0000
  Therm.resistivity(mK/W): 0.0000
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Durchschnitte ---
Durchschnitt pro Feature:
  KS1295[%]: 16.8960
  6082[%]: 12.6720
  2024[%]: 12.8700
  bat-box[%]: 22.9020
  3003[%]: 11.3520
  4032[%]: 23.3080
  Al: 90.4041
  Si: 5.4222
  Cu: 1.5518
  Ni: 0.6507
  Mg: 0.8311
  Mn: 0.4334
  Fe: 0.4295
  Cr: 0.0587
  Ti: 0.0520
  Zr: 0.0214
  V: 0.0245
  Zn: 0.1205
  Vf_FCC_A1: 88.1590
  Vf_DIAMOND_A4: 3.8334
  Vf_AL15SI2M4: 1.9230
  Vf_AL3X: 0.0022
  Vf_AL6MN: 0.4111
  Vf_AL3NI2: 0.7984
  Vf_AL3NI_D011: 0.7237
  Vf_AL7CU4NI: 0.7138
  Vf_AL2CU_C16: 0.0405
  Vf_Q_ALCUMGSI: 0.3109
  Vf_AL7CU2FE: 0.0036
  Vf_MG2SI_C1: 0.5092
  Vf_AL9FE2SI2: 0.5782
  Vf_AL18FE2MG7SI10: 0.2541
  eut. frac.[%]: 61.3070
  eut. T (Â°C): 589.1441
  T_FCC_A1: 616.7837
  T_DIAMOND_A4: 541.6167
  T_AL15SI2M4: 656.7543
  T_AL6MN: 177.6541
  T_AL3NI2: 537.4104
  T_AL3NI_D011: 500.3107
  T_AL7CU4NI: 451.5398
  T_AL2CU_C16: 192.3819
  T_Q_ALCUMGSI: 402.0999
  T_AL7CU2FE: 431.8695
  T_MG2SI_C1: 525.2677
  T_AL9FE2SI2: 399.6218
  T_AL18FE2MG7SI10: 516.4944
  T(liqu): 658.4340
  T(sol): 539.0384
  delta_T: 119.3956
  delta_T_FCC: 161586.6156
  delta_T_Al15Si2M4: 117.7159
  delta_T_Si: 2.5783
  CSC: 0.4669
  YS(MPa): 289.1895
  hardness(Vickers): 88.4539
  CTEvol(1/K)(20.0-300.0Â°C): 0.0001
  Density(g/cm3): 2.6909
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 12715684.0000
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 27.6050
  Therm.conductivity(W/(mK)): 175.2898
  Therm. diffusivity(m2/s): 0.0001
  Therm.resistivity(mK/W): 0.0057
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Distanzen ---
Durchschnittliche euklidische Distanz zwischen den Punkten: 956761.9422
Minimale Distanz: 83998.3115
Maximale Distanz: 3428017.3536
## K-Means 5000

===== DATAFRAME ANALYSE =====
Anzahl der Datenpunkte: 5000
Anzahl der Dimensionen: 67

--- Varianz ---
Durchschnittliche Varianz über alle Features: 8076752672.7149
Varianz pro Feature:
  KS1295[%]: 209.3659
  6082[%]: 218.9420
  2024[%]: 231.1611
  bat-box[%]: 263.6586
  3003[%]: 201.2389
  4032[%]: 386.9672
  Al: 9.5692
  Si: 6.5590
  Cu: 0.5010
  Ni: 0.1188
  Mg: 0.0187
  Mn: 0.0318
  Fe: 0.0052
  Cr: 0.0003
  Ti: 0.0003
  Zr: 0.0000
  V: 0.0000
  Zn: 0.0033
  Vf_FCC_A1: 13.8396
  Vf_DIAMOND_A4: 5.1371
  Vf_AL15SI2M4: 0.3911
  Vf_AL3X: 0.0000
  Vf_AL6MN: 0.0829
  Vf_AL3NI2: 0.2310
  Vf_AL3NI_D011: 0.3495
  Vf_AL7CU4NI: 0.1613
  Vf_AL2CU_C16: 0.0033
  Vf_Q_ALCUMGSI: 0.0325
  Vf_AL7CU2FE: 0.0000
  Vf_MG2SI_C1: 0.0215
  Vf_AL9FE2SI2: 0.0647
  Vf_AL18FE2MG7SI10: 0.0136
  eut. frac.[%]: 351.9703
  eut. T (Â°C): 602.2607
  T_FCC_A1: 376.7272
  T_DIAMOND_A4: 1797.1971
  T_AL15SI2M4: 86.1644
  T_AL6MN: 6183.2055
  T_AL3NI2: 649.8445
  T_AL3NI_D011: 21255.8688
  T_AL7CU4NI: 4403.1465
  T_AL2CU_C16: 4171.7765
  T_Q_ALCUMGSI: 1844.3258
  T_AL7CU2FE: 1099.8846
  T_MG2SI_C1: 2011.9365
  T_AL9FE2SI2: 7691.3136
  T_AL18FE2MG7SI10: 932.3356
  T(liqu): 42.5786
  T(sol): 24.7957
  delta_T: 87.8945
  delta_T_FCC: 8478141373.5317
  delta_T_Al15Si2M4: 137.2797
  delta_T_Si: 1815.3387
  CSC: 0.0040
  YS(MPa): 2182.3159
  hardness(Vickers): 203.7973
  CTEvol(1/K)(20.0-300.0Â°C): 0.0000
  Density(g/cm3): 0.0003
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 532664228123.7867
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 0.0104
  Therm.conductivity(W/(mK)): 74.1350
  Therm. diffusivity(m2/s): 0.0000
  Therm.resistivity(mK/W): 0.0000
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Durchschnitte ---
Durchschnitt pro Feature:
  KS1295[%]: 15.1285
  6082[%]: 15.6222
  2024[%]: 15.6935
  bat-box[%]: 16.1099
  3003[%]: 14.8757
  4032[%]: 22.5701
  Al: 90.6276
  Si: 5.1321
  Cu: 1.5852
  Ni: 0.6068
  Mg: 0.8112
  Mn: 0.4955
  Fe: 0.4470
  Cr: 0.0584
  Ti: 0.0524
  Zr: 0.0241
  V: 0.0268
  Zn: 0.1328
  Vf_FCC_A1: 88.1635
  Vf_DIAMOND_A4: 3.5501
  Vf_AL15SI2M4: 2.1632
  Vf_AL3X: 0.0022
  Vf_AL6MN: 0.4561
  Vf_AL3NI2: 0.7670
  Vf_AL3NI_D011: 0.6227
  Vf_AL7CU4NI: 0.7553
  Vf_AL2CU_C16: 0.0098
  Vf_Q_ALCUMGSI: 0.3201
  Vf_AL7CU2FE: 0.0031
  Vf_MG2SI_C1: 0.4766
  Vf_AL9FE2SI2: 0.5528
  Vf_AL18FE2MG7SI10: 0.2399
  eut. frac.[%]: 59.4770
  eut. T (Â°C): 588.5162
  T_FCC_A1: 618.6032
  T_DIAMOND_A4: 549.7967
  T_AL15SI2M4: 658.1265
  T_AL6MN: 187.0951
  T_AL3NI2: 537.7382
  T_AL3NI_D011: 479.9473
  T_AL7CU4NI: 450.3900
  T_AL2CU_C16: 197.5596
  T_Q_ALCUMGSI: 414.6069
  T_AL7CU2FE: 436.5091
  T_MG2SI_C1: 524.8161
  T_AL9FE2SI2: 395.4865
  T_AL18FE2MG7SI10: 513.4978
  T(liqu): 659.0587
  T(sol): 538.6120
  delta_T: 120.4467
  delta_T_FCC: 153833.8292
  delta_T_Al15Si2M4: 119.5145
  delta_T_Si: 11.1847
  CSC: 0.4576
  YS(MPa): 284.2417
  hardness(Vickers): 86.9523
  CTEvol(1/K)(20.0-300.0Â°C): 0.0001
  Density(g/cm3): 2.6938
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 12737287.1200
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 27.6174
  Therm.conductivity(W/(mK)): 175.3837
  Therm. diffusivity(m2/s): 0.0001
  Therm.resistivity(mK/W): 0.0057
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Distanzen ---
Durchschnittliche euklidische Distanz zwischen den Punkten: 850099.4424
Minimale Distanz: 5032.8479
Maximale Distanz: 4285775.5835
## Sample 5000

===== DATAFRAME ANALYSE =====
Anzahl der Datenpunkte: 5000
Anzahl der Dimensionen: 67

--- Varianz ---
Durchschnittliche Varianz über alle Features: 7111637058.5144
Varianz pro Feature:
  KS1295[%]: 237.8106
  6082[%]: 223.8208
  2024[%]: 231.1599
  bat-box[%]: 236.5785
  3003[%]: 230.8281
  4032[%]: 244.3628
  Al: 8.1876
  Si: 5.3143
  Cu: 0.5126
  Ni: 0.1110
  Mg: 0.0195
  Mn: 0.0290
  Fe: 0.0050
  Cr: 0.0003
  Ti: 0.0003
  Zr: 0.0000
  V: 0.0000
  Zn: 0.0035
  Vf_FCC_A1: 12.3175
  Vf_DIAMOND_A4: 4.0933
  Vf_AL15SI2M4: 0.3278
  Vf_AL3X: 0.0000
  Vf_AL6MN: 0.0856
  Vf_AL3NI2: 0.2621
  Vf_AL3NI_D011: 0.2760
  Vf_AL7CU4NI: 0.1640
  Vf_AL2CU_C16: 0.0101
  Vf_Q_ALCUMGSI: 0.0340
  Vf_AL7CU2FE: 0.0000
  Vf_MG2SI_C1: 0.0198
  Vf_AL9FE2SI2: 0.0451
  Vf_AL18FE2MG7SI10: 0.0113
  eut. frac.[%]: 324.8359
  eut. T (Â°C): 613.4166
  T_FCC_A1: 298.9459
  T_DIAMOND_A4: 1432.0762
  T_AL15SI2M4: 78.9926
  T_AL6MN: 6581.5981
  T_AL3NI2: 691.9969
  T_AL3NI_D011: 23906.6831
  T_AL7CU4NI: 4613.5641
  T_AL2CU_C16: 4741.3691
  T_Q_ALCUMGSI: 2159.1039
  T_AL7CU2FE: 1089.8044
  T_MG2SI_C1: 2801.7445
  T_AL9FE2SI2: 6207.1030
  T_AL18FE2MG7SI10: 898.0196
  T(liqu): 41.3928
  T(sol): 26.2706
  delta_T: 87.4866
  delta_T_FCC: 8944188651.6486
  delta_T_Al15Si2M4: 129.7439
  delta_T_Si: 1416.8677
  CSC: 0.0040
  YS(MPa): 1770.7390
  hardness(Vickers): 165.6368
  CTEvol(1/K)(20.0-300.0Â°C): 0.0000
  Density(g/cm3): 0.0003
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 467535432690.6469
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 0.0085
  Therm.conductivity(W/(mK)): 64.3719
  Therm. diffusivity(m2/s): 0.0000
  Therm.resistivity(mK/W): 0.0000
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Durchschnitte ---
Durchschnitt pro Feature:
  KS1295[%]: 16.6419
  6082[%]: 16.1898
  2024[%]: 16.1759
  bat-box[%]: 16.3693
  3003[%]: 16.6280
  4032[%]: 17.9950
  Al: 90.9512
  Si: 4.7844
  Cu: 1.6277
  Ni: 0.5782
  Mg: 0.7907
  Mn: 0.5276
  Fe: 0.4462
  Cr: 0.0576
  Ti: 0.0535
  Zr: 0.0244
  V: 0.0274
  Zn: 0.1311
  Vf_FCC_A1: 88.4085
  Vf_DIAMOND_A4: 3.2369
  Vf_AL15SI2M4: 2.2746
  Vf_AL3X: 0.0022
  Vf_AL6MN: 0.4613
  Vf_AL3NI2: 0.7772
  Vf_AL3NI_D011: 0.5496
  Vf_AL7CU4NI: 0.7676
  Vf_AL2CU_C16: 0.0137
  Vf_Q_ALCUMGSI: 0.3305
  Vf_AL7CU2FE: 0.0035
  Vf_MG2SI_C1: 0.4491
  Vf_AL9FE2SI2: 0.5176
  Vf_AL18FE2MG7SI10: 0.2177
  eut. frac.[%]: 57.7150
  eut. T (Â°C): 589.6073
  T_FCC_A1: 621.1761
  T_DIAMOND_A4: 549.3167
  T_AL15SI2M4: 657.4927
  T_AL6MN: 194.2464
  T_AL3NI2: 537.4683
  T_AL3NI_D011: 467.7643
  T_AL7CU4NI: 456.1776
  T_AL2CU_C16: 202.2249
  T_Q_ALCUMGSI: 414.8659
  T_AL7CU2FE: 437.7085
  T_MG2SI_C1: 521.3507
  T_AL9FE2SI2: 387.1705
  T_AL18FE2MG7SI10: 511.6004
  T(liqu): 658.4017
  T(sol): 538.2564
  delta_T: 120.1453
  delta_T_FCC: 162752.2077
  delta_T_Al15Si2M4: 119.2363
  delta_T_Si: 11.0603
  CSC: 0.4566
  YS(MPa): 279.2169
  hardness(Vickers): 85.4197
  CTEvol(1/K)(20.0-300.0Â°C): 0.0001
  Density(g/cm3): 2.6961
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 12797166.1200
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 27.6312
  Therm.conductivity(W/(mK)): 175.9762
  Therm. diffusivity(m2/s): 0.0001
  Therm.resistivity(mK/W): 0.0057
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Distanzen ---
Durchschnittliche euklidische Distanz zwischen den Punkten: 796721.2029
Minimale Distanz: 175.0391
Maximale Distanz: 4029652.9712
## Sample 50000

===== DATAFRAME ANALYSE =====
Anzahl der Datenpunkte: 50000
Anzahl der Dimensionen: 67

--- Varianz ---
Durchschnittliche Varianz über alle Features: 6993686476.8667
Varianz pro Feature:
  KS1295[%]: 232.6057
  6082[%]: 231.6155
  2024[%]: 232.3958
  bat-box[%]: 231.1143
  3003[%]: 232.7150
  4032[%]: 234.8210
  Al: 8.0153
  Si: 5.1724
  Cu: 0.5276
  Ni: 0.1084
  Mg: 0.0197
  Mn: 0.0286
  Fe: 0.0049
  Cr: 0.0003
  Ti: 0.0003
  Zr: 0.0000
  V: 0.0000
  Zn: 0.0036
  Vf_FCC_A1: 12.2181
  Vf_DIAMOND_A4: 3.9784
  Vf_AL15SI2M4: 0.3276
  Vf_AL3X: 0.0000
  Vf_AL6MN: 0.0884
  Vf_AL3NI2: 0.2587
  Vf_AL3NI_D011: 0.2688
  Vf_AL7CU4NI: 0.1676
  Vf_AL2CU_C16: 0.0080
  Vf_Q_ALCUMGSI: 0.0350
  Vf_AL7CU2FE: 0.0000
  Vf_MG2SI_C1: 0.0197
  Vf_AL9FE2SI2: 0.0444
  Vf_AL18FE2MG7SI10: 0.0113
  eut. frac.[%]: 332.0983
  eut. T (Â°C): 610.9032
  T_FCC_A1: 290.0812
  T_DIAMOND_A4: 1478.7533
  T_AL15SI2M4: 74.2021
  T_AL6MN: 6610.4774
  T_AL3NI2: 661.8714
  T_AL3NI_D011: 24130.0913
  T_AL7CU4NI: 4601.3941
  T_AL2CU_C16: 4844.4017
  T_Q_ALCUMGSI: 2193.4181
  T_AL7CU2FE: 1087.3487
  T_MG2SI_C1: 2808.8110
  T_AL9FE2SI2: 5922.2736
  T_AL18FE2MG7SI10: 904.7375
  T(liqu): 41.3331
  T(sol): 27.2188
  delta_T: 90.4178
  delta_T_FCC: 8794205497.5933
  delta_T_Al15Si2M4: 127.2007
  delta_T_Si: 1472.8848
  CSC: 0.0040
  YS(MPa): 1738.0966
  hardness(Vickers): 162.4843
  CTEvol(1/K)(20.0-300.0Â°C): 0.0000
  Density(g/cm3): 0.0003
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 459782726751.5911
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 0.0083
  Therm.conductivity(W/(mK)): 63.7955
  Therm. diffusivity(m2/s): 0.0000
  Therm.resistivity(mK/W): 0.0000
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Durchschnitte ---
Durchschnitt pro Feature:
  KS1295[%]: 16.5127
  6082[%]: 16.5426
  2024[%]: 16.4872
  bat-box[%]: 16.4120
  3003[%]: 16.5170
  4032[%]: 17.5285
  Al: 91.0164
  Si: 4.7158
  Cu: 1.6356
  Ni: 0.5697
  Mg: 0.7912
  Mn: 0.5308
  Fe: 0.4446
  Cr: 0.0580
  Ti: 0.0539
  Zr: 0.0244
  V: 0.0273
  Zn: 0.1324
  Vf_FCC_A1: 88.4699
  Vf_DIAMOND_A4: 3.1746
  Vf_AL15SI2M4: 2.2833
  Vf_AL3X: 0.0022
  Vf_AL6MN: 0.4622
  Vf_AL3NI2: 0.7756
  Vf_AL3NI_D011: 0.5299
  Vf_AL7CU4NI: 0.7728
  Vf_AL2CU_C16: 0.0128
  Vf_Q_ALCUMGSI: 0.3324
  Vf_AL7CU2FE: 0.0035
  Vf_MG2SI_C1: 0.4474
  Vf_AL9FE2SI2: 0.5097
  Vf_AL18FE2MG7SI10: 0.2169
  eut. frac.[%]: 57.3389
  eut. T (Â°C): 589.9235
  T_FCC_A1: 621.6571
  T_DIAMOND_A4: 549.0118
  T_AL15SI2M4: 657.6023
  T_AL6MN: 194.3328
  T_AL3NI2: 537.6561
  T_AL3NI_D011: 465.7942
  T_AL7CU4NI: 457.1773
  T_AL2CU_C16: 202.9009
  T_Q_ALCUMGSI: 415.7930
  T_AL7CU2FE: 437.6705
  T_MG2SI_C1: 521.8054
  T_AL9FE2SI2: 384.6726
  T_AL18FE2MG7SI10: 510.6636
  T(liqu): 658.4069
  T(sol): 538.1715
  delta_T: 120.2354
  delta_T_FCC: 162524.4458
  delta_T_Al15Si2M4: 119.4308
  delta_T_Si: 10.8403
  CSC: 0.4561
  YS(MPa): 277.9114
  hardness(Vickers): 85.0218
  CTEvol(1/K)(20.0-300.0Â°C): 0.0001
  Density(g/cm3): 2.6964
  Volume(m3/mol): 0.0000
  El.conductivity(S/m): 12811825.5520
  El. resistivity(ohm m): 0.0000
  heat capacity(J/(mol K)): 27.6338
  Therm.conductivity(W/(mK)): 176.1354
  Therm. diffusivity(m2/s): 0.0001
  Therm.resistivity(mK/W): 0.0057
  Linear thermal expansion (1/K)(20.0-300.0Â°C): 0.0000
  Technical thermal expansion (1/K)(20.0-300.0Â°C): 0.0000

--- Distanzen ---
Durchschnittliche euklidische Distanz zwischen den Punkten: 789593.0059
Minimale Distanz: 15.1320
Maximale Distanz: 4210894.2907
