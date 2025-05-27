## RadViz

- included correlation / sensitivity / volatility data in RadViz
- use arrows where direction+length = correlation / thickness = volatility / color = sensitivity
	- the exact rendering/visuals can be changed later
- note: correlation / sensitivity / volatility data used by arrows is always based on the whole dataset (regardless of which dataset is shown in the RadViz)

### Example

![](radviz+sens-vol-corr.png)

### Radar Plot for Comparison
![](sens-vor-corr_radar.png)

## Testing Another Approach for Visual Analysis of Input/Output Parameter Relationship

- last week: analyze output parameter (feature) behavior based on a given start- and target mixture (=a directional 1D segment in 6D input parameter space)
- but: "where to start?"
- idea: a "feature optimizer view"
	- user defines some output parameter (features) of interest
	- the dataset is sorted by those features (rationale: simple to minimize/maximize or threshold a specific output value)
	- the user can then select data-point regions of "interest" to filter the dataset
	- based on the selection, the user gets shown input parameters that yield the desired output values


### Example

#### User Input Panel

![](ftopt_settings.png)

- the user selects a base dataset
- defines output parameters of interest (ordered by priority)
- can now select lower and upper bounds of data-point ids (relative to the order as described above)

#### Output Parameter Plots

![](ftopt_plots.png)

- shows ordered output parameters
- x-axis = id (relative to order)
- y-axis = output value

#### Corresponding Input Parameters as RadViz

![](ftopt_radviz.png)

- the color indicates the data-point id (=order of data-points according to first selected output feature)

#### Input+Output Parameters with Parallel Coordinates

![](ftopt_parallel.png)

- the color also indicates the data-point id (like in the RadViz)

### Use Filtering / Selection

#### User Defines Selection of Interesting Data-Points

![](ftopt_settings_filtered.png)

#### Output Parameter Plots Update Accordingly

![](ftopt_plots_filtered.png)

#### User Gets Information about Suitable Input Parameters

##### As RadViz

![](ftopt_radviz_filtered.png)

#### With Parallel Coordinates

![](ftopt_parallel_filtered.png)

