## RadViZ


### Implementing Interactive RadViz

* reimplemented **RadViz** in **plotly**
* embedded in **dash**-App
* made **clustered data** available to **RadViz**


#### Current Feature Progress

* interactive selection of desired dataset (full, clustered, etc.)
* interactive selection of features (category) (Input, Chemical Composition, etc.)
* interactive selection of color encoded feature
* interactive selection of dot size and opacity
* interactively choose whether to algorithmically optimize feature order with TSP

![](interactive-radviz_screenshot.png)


#### Main Problems

* poor performance for large datasets
* **integration into main application**
* code design, specification and structure


#### Missing Features (hopefully coming next week)

* option for automatically arranging features with distance proportional to correlation
* option for dragging anchor points of features around freely


#### Planned Features

* **well defined specification for better project integration**
* using multiple color scales to simultaneously visualize multiple color encoded features in one radviz diagram
* dynamic resampling to optimize performance for large datasets
* radviz-optimized "zooming"
* allow for hierarical structuring of points such that points from a "higher level" can be clicked to show points from a "lower level"
