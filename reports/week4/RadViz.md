## RadViz

### Feature Progress

- this week: mainly code **design** and **specification** with focus on **project integration** (WIP)
- added **arrow indicators** for anchor points of features
- some features for selection and coordinated views
	- added **cursor marker**
	- added **directional marker**
	- added **marking of selected points**

#### Arrow Indicators

![](radviz_feature-arrows.png)

Those arrows each show the correlation with a selected feature (in this case: hardness) as an example use case for the arrow indicators.
It is also possible (and planned) to vary the **color** and **width** of each arrow to depict further attributes like sensitivity, volatility etc.

### Testing Coordinated Views

#### Cursor Marker

![](radviz_marker_sliders.png)
![](radviz_marker.png)

This example shows a selected input parameter configuration. The marker in the RadViz diagram gives the user a spatial indicator of their selection. 

#### Directional Marker

![](radviz_direction-marker_sliders.png)
![](radviz_direction-marker.png)

In this example the user selects a "start"- and a "target"-input mixture. This yields a 1 dimensional segment within the 6 dimensional input parameter space and a direction which is shown by the directional marker in the RadViz diagram.

#### Marking Selected Points

![](radviz_marked-points.png)
![](radviz_marked-points_plot.png)

Using the configuration from above, the user now selects one or more target attributes (for example here: hardness) which they want to analyze along this 1 dimensional input segment. The program now computes a given amount of uniformly distributed sample points along this segment and selects the nearest neighbor in the input parameter space for each of those. The selected points are marked with different colors in the RadViz diagram which is coordinated with the feature plot below which now shows the approximate trend of this feature along the given 1 dimensional segment.

**Note:** The selected points do not necessarily lie on the given segment or any segment at all for the following reasons:

- all segments in the 6 dimensional input parameter space map to a segment in radviz, **but**
- the used dataset was clustered into 5000 points with k-means using **all** attributes
	- points in the input parameter space are sparse (5000 points total, but 1000 sample points on the segment = few neighbors)
	- points in the input parameter space are no longer uniformly distributed (segments in this space are uncommon)
- points which are far away from the segment in the 6 dimensional space can be mapped into RadViz space such that they are near or even on the segment in RadViz space