# Contest Progress as of Week 8

## Legend

🔴 = (almost) no progress
🟡 = some first progress
🟢 = advanced progress / finished

## Tasks

The task descriptions are taken from the [2025 IEEE SciVis Contest Website](https://sciviscontest2025.github.io/tasks/).

### Introduction (Website)

This year, the contest is looking into the visualization-supported discovery of novel recycle-based metallic materials: aluminium alloys for combustion engine pistons are high-performance materials with complex multi-element chemical compositions. Due to the current shift towards e-mobility, a large amount of pistons made of these alloys will become available as combustion engines reach their end of life. As a result, in the upcoming years these alloys, with their broad range of compositions and a myriad of valuable chemical elements, will represent a large and diverse materials source that can be exploited for developing new recycle-based alloys. The hypothesis in terms of the material discovery challenge is that a mixture of several scrap materials (3-6 alloys) can yield a sustainable path for novel alloy designs with superior properties across different application fields.

### Challenge 1 (Website) 🟡

Material Scientists are increasingly employing simulations to predict the properties of novel alloy candidates using high-throughput combinatoric approaches. These simulations cover a large search space of chemical compositions and materials properties and, therefore, researchers have to deal with multidimensional data to find optimum and robust solutions. Currently, mainly parallel coordinate plots as well as scatter plots are used to get an impression of the composition–microstructure–properties relationship of the alloys designed virtually, i.e., only selected input and output parameters are visualized to find a correlation.

#### Challenge 1: Questions and Problem Statement Summary 🟡

###### Want to Find *optimal alloy candidates* in Large Search Space of Chemical Compositions and Material Properties (Multidimensional Data) 🟡

- developed tool prototypes that may help with this issue
- but: what are common optimization goals when exploring alloy candidates? -> domain specific issue  

###### Analyze Composition–Microstructure–Properties Relationship 🟢

- Mutual Information

![](../week1/image-7.png)

![](../week1/image-8.png)

###### Current *Main Problem*: Only *Selected* Input/Output Parameters Are Considered 🟢

- some of our prototypes consider all parameters and therefore yield a "global" insight

#### Task 1 (Website) 🟢

For a proper global determination of interactions between all considered parameters, more sophisticated multi-dimensional visualization techniques are required. Contestants are expected to develop multi-dimensional data visualization methods to generate overview on all simulated candidate materials. Research directions could, e.g., follow the paths of dimensionality reduction and visualization of respective embedding spaces or provide suitable means to visualize correlations in in- and outputs as well as the sensitivity of specific inputs on respective outputs.

##### Task 1: Summary 🟢

###### Visualize *Global* Interactions between *All* Considered Parameters 🟢

- MI Heatmap

![](param-relationship.png)

###### (Novel) Multi-Dimensional Visualization 🟢

- RadViz

![](../week5/ftopt_radviz.png)

- Parallel Coordinates

![](../week5/ftopt_parallel.png)

- Embedding Spaces

![](vae.png)

###### Create Overview on *All* Simulated Candidate Materials 🟢

- using Latent Space Visualization

![](../week2/image.png) 


###### Dimension Reduction + Embedding Space Visualization 🟢

* Auto Encoders

![](../week1/image-10.png)

* PCA

![](../week1/image-11.png)

* t-SNE

![](../week1/image-12.png)

* UMAP

![](../week1/image-13.png)

###### Visualize In-/Output Correlation 🟢

- via correlation matrices

![](../week2/corr_input_hardness.png)

###### Visualize Sensitivity of Specific Inputs on Outputs 🟢

- via Radar Plots:

![](../week5/sens-vor-corr_radar.png)

#### Task 2 (Website) 🟡

In order to help reveal promising material design candidates explorative visualization techniques need to be provided which facilitate the exploration and comparison of candidates with respect to composition – microstructure – properties of the alloy compositions (i.e. between input and output data) generated from scrap mixtures.

##### Task 2: Summary 🟢

###### Explorative Visualization Techniques 🟢

- Regression-Aligned Embeddings / Compass Rose

![](compass.png)

- Clustering for Performance/Clarity

![](clustering1.png)

![](clustering2.png)

###### Exploration/Comparison of Material Candidates Based on Input/Output Parameters 🟢

- an experimental interactive view for exploring/comparing material candidates with certain features

![](../week5/ftopt_settings_filtered.png)

![](../week5/ftopt_radviz_filtered.png)

![](../week5/ftopt_parallel_filtered.png)

### Challenge 2 (Website) 🟡

Due to the complexity of the simulation and respective computational efforts, only subsets of combinations can be sampled. The complexity of respective simulations is even further elevated when mixing more scrap materials. Subtle changes in the material composition may yield strong impacts in the simulated parameters. With the target of identifying chemical compositions that possess ideal target parameters for a specific application, optimization algorithms are used. In this challenge (intermediate) results from the multi-dimensional visualization and analysis should therefore be used to communicate with respective optimization algorithms.

#### Challenge 2: Questions and Problem Statement Summary 🔴

###### Use Visualization/Analysis to Support *Optimization Algorithms*  (to Identify Chemical Compositions with Desired Target Parameters) 🔴

- some prototypes, but they require a lot of additional development and improvements

#### Task 1 (Website) 🟡

For the exploration of alloy combination methodologies of visual steering should be explored. Interactive tools should be developed and applied to help understand how to determine the direction in which the optimization should go. Related research targets for this purpose could, e.g., be the exploration of the sensitivity of inputs versus the generated output or the stability / volatility of output regions with respect to their inputs.

##### Task 1: Summary 🟡

###### Develop/Apply Interactive/Explorative Visual Steering Tools for Determining Optimization Direction of Alloy Combinations 🟡

- RadViz for Interactive Exploration/Comparison of Target Output Parameters along given Input Directions

![](../week4/radviz_direction-marker_sliders.png)

![](../week4/radviz_marked-points.png)

![](../week4/radviz_marked-points_plot.png)

###### Explore Sensitivity of Inputs on Generated Outputs 🟢

- using annotations on RadViz

![](radviz_sens.png)

###### Explore Stability/Volatility of Output Regions Based on Their Inputs 🟡

- using RadViz for Sensitivity Regions

![](radviz_sens-region.jpeg)