# Week 1

# Overview on dataset, focused on the properties

## Inputs
Are generated with even discrete steps for all 6 input variables to create all possible mixing ratios (within a given mixing resolution).

![alt text](image-1.png)
![alt text](image.png)

## Input Composition 
![alt text](image-4.png)
# Properties

![alt text](image-3.png)
![alt text](image-5.png)

## Correlations
Pearson Correlation shows a lot of linear but also some nonlinear relations. This indicates that a dimension reduction like PCA might work good on the isolated Property Category.
![alt text](image-2.png)

## Clustering
May be used to reduce the total amount of shown datapoints with exploration abilities that expand clusters again!

## Informativity
Another metric, that tells about dependency of variables is Mutual Information (MI).
Its non negative: close to 0 -> independent variables.
We calculate it with from sklearn.feature_selection import  mutual_info_regression which is based on entropy estimation from nearest neighbour distances!
This can be useful to see how the information flows, for example to see if INP -> Properties or INP -> Micro/Chem -> Properties are better mappings when using learning algorithms!

### Results:
![alt text](image-6.png)
We see that Input has Property depends least on Inputs and more on Chemistry and Microstructure. Microstructure makes a lot of sense, as a lot of given properties are related to it (Density, Volume, Hardness etc)
![alt text](image-7.png)
![alt text](image-8.png)
 
## Dimension Reduction

We try PCA, UMAP, t-SNE and Latent Space visualization of Autoencoders

PCA on all Columns:
![alt text](image-9.png)
Explained Variance Ratio: [0.40520373 0.2056418 ] -> 60% explained in 2 dimensions

Trying Kernel PCA:
 KernelPCA component 'variance' ratios: [0.1556965  0.12606556 0.12055965 0.10754216 0.09227384 0.08900758
 0.0849721  0.08053617 0.07455583 0.06879061]
Cumulative: [0.1556965  0.28176206 0.40232171 0.50986387 0.60213771 0.69114529
 0.7761174  0.85665356 0.93120939 1.        ]

 Maybe another kernel might do better, this is worse than direct PCA

looking at the columns in categories gives this image of their linearity!
[('Inputs', array([0.2, 0.2])), ('Chemistry', array([0.37401018, 0.3531692 ])), ('Microstructure', array([0.31159183, 0.22913918])), ('Properties', array([0.860018  , 0.12423161]))]
We see that inputs are not linearly dependent, which makes sense. Chemistry can be reduces to 2D with 70% information retainment, Microstructure loses a bit more with 55% retained. Properties however seems very metric and linear having 98% of variance captured!

In the following we looked closer at the Properties and worked with the categories isolated from each other in the hope of finding a good purposive visualization.

### Results:


In 2D:
![alt text](image-10.png)
![alt text](image-11.png)
![alt text](image-12.png)
![alt text](image-13.png)

Evaluating 2D embeddings:

                    MSE        R2        trustworthiness       distance_correlation

    Autoencoder2D  0.003273  0.996731         0.997589              0.961689

    PCA2D          0.015872  0.983722         0.997860              0.999466

    t-SNE2D             NaN       NaN         0.998424              0.947733

    UMAP2D              NaN       NaN         0.996309              0.831793

In 3D:
Evaluating embeddings:

                    MSE        R2        trustworthiness       distance_correlation

    Autoencoder  0.002459  0.997420         0.996578              0.931419

    PCA          0.007204  0.992408         0.998355              0.999802

    t-SNE             NaN       NaN         0.998958              0.966867

    UMAP              NaN       NaN         0.997521              0.913240

-> MSE and R2: reconstruction of data is correct: best Autoencoder probably due to the ability to factor in nonlinear relationship in contrast to PCA

trustworthiness: how well local neighbhourhood is preserved, all do very good 

distance correlation: how well global structure is preserved: PCA leads per definition and obv. tsne and umap are less good. Here AE is also beaten.

Total information capture is highest with AE! (nonlinear relations in reconstruction)


## A further look at Autoencoders for the 4 Categories:
![alt text](image-14.png)

Training a conditional AE: Inputs -> Properties
![alt text](image-15.png)
![alt text](image-16.png)
![alt text](image-17.png)

# Trying a latent based visualization

![alt text](image-19.png)
![alt text](image-20.png)


## Adding general Navigation

We can run a linear regression to find in which direction certain attributes increase in the latent space. If there is not a huge spread, then we can create a Compass Rose for them. The ones with higher spreads have hotspot lines atm.
![alt text](image-18.png)


### And candidate search
![alt text](image-21.png)
![alt text](image-23.png)
![alt text](image-22.png)


As well as candidate projection through the conditional AE!

# Thoughts
Maybe create a good hybrid visualization? Properties seem to really nicely reduce and Inputs may be shown in a RadViz Plot. However Microstructure and Chemistry are not wholly explored. It might be beneficial to train a transform of Inp -> MICRO,CHEM -> Prop