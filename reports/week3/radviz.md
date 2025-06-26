## RadViz


### Trying to Understand Intuition Behind Grid-Like Pattern in RadViz Projection


![](radviz-analysis_1_radviz.png)
![](radviz-analysis_1.png)

![](radviz-analysis_2_radviz.png)
![](radviz-analysis_2.png)

![](radviz-analysis_3_radviz.png)
![](radviz-analysis_3.png)

![](radviz-analysis_4_radviz.png)
![](radviz-analysis_4.png)

![](radviz-analysis_5_radviz.png)
![](radviz-analysis_5.png)


### Implementing Interactive RadViz

* reimplemented **RadViz** in **plotly**
* embedded in **dash**-App
* made **clustered data** available to **RadViz**
* implemented feature anchor placement according to pearson correlation


#### Current Feature Progress

* interactive selection of desired dataset (full, clustered, etc.)
* interactive selection of features (category) (Input, Chemical Composition, etc.)
* interactive selection of color encoded feature
* interactive selection of dot size and opacity
* interactively choose whether to algorithmically optimize feature order with TSP
* interactively choose whether to use correlation to place feature anchors

##### Interactive Version

![](interactive-radviz_screenshot_normal.png)

##### Compared to Static Version (From Last Week)

![](../week2/properties_ks1295.png)


#### Anchor Placement with Correlation

![](interactive-radviz_screenshot_corr.png)

##### Correlation Matrix for Comparison

![](../week2/corr_properties_ks1295.png)


#### Main Problems

* poor performance for large datasets
* **integration into main application**
* code design, specification and structure


#### Missing Features (hopefully coming next week)

* option for dragging anchor points of features around freely


#### Planned Features

* **well defined specification for better project integration**
* using multiple color scales to simultaneously visualize multiple color encoded features in one radviz diagram
* dynamic resampling to optimize performance for large datasets
* radviz-optimized "zooming"
* allow for hierarical structuring of points such that points from a "higher level" can be clicked to show points from a "lower level"
