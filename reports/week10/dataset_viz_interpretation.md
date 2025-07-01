
# Week 10: Interpretation of the Dataset using our Visualizations - Current Observations / Questions / Application Scenarios / To-Dos (Relating to the Contest)

## Composition-Microstructure-Properties Relationship

- mainly used MI-Matrix for this purpose

![](../week1/image-7.png)

- strong relationship between **microstructural** and **mechanical/thermophysical parameters**
- strong relationship between **chemical composition** and **microstructural parameters**
- strong relationship between **input parameters** and **chemical composition** (and some microstructural parameters)
- relatively strong relationship between **chemical composition** and **mechanical/thermophysical parameters**
- relatively weak relationship between **input parameters** and **mechanical/thermophysical parameters**
- suggests the following information flow: **Inputs -> (Chemistry <-> Microstructure) -> Properties**

## *Global* Interactions between *All* Considered Parameters

- MI-Matrix:

![](../week8/param-relationship.png)

- there are some hot spots
- strong relationship between **vanadium** and **zirconium** content
- strong relation ship between **nickel content** and the **solidification interval of the alpha-aluminum matrix (primary) phase** (delta_T_FCC)
	- my guess: that could mean that nickel has a strong impact on how well an alloy can be melted/separated into their individual phases
- delta_T_FCC is somewhat related to some other various properties
- there is often fairly strong relationship between mechanical/thermophysical parameters
- we see the most related chemical components of some input alloys
	- KS1295: Ni + Zr + V
	- 2024: Si
	- bat-box: Zn + Mn + Fe + Mg
	- 4032: Ni
	- 6032: Zn + Fe
	- 3003: Mg + Zr + V

## Overview on All Candidate Materials

## In-/Output Correlation

## Sensitivity of Inputs on Outputs

## Exploration/Comparison of Material Candidates Based on Input/Output Parameters

### Example Problem 1: Minimizing/Maximizing specific Target Parameters

#### Example Scenario 1: Find Hard Material with Low Density

- use our feature optimizer to find interesting candidate materials

![](../week5/ftopt_settings_filtered.png)

![](../week5/ftopt_radviz_filtered.png)

![](../week5/ftopt_parallel_filtered.png)

![[../week5/ftopt_plots_filtered.png]]

- the orange data-point could be an interesting candidate material and should be further investigated

## Analyze Optimization Directions for Alloy Combinations

### Example Problem 1: Analyze Different Optimization Directions in Input Space Based on Previously Found Material Candidates

#### Example Scenario 1: Take Previous Candidate from Exploration (Max Hardness / Min Density) and Do Directional Optimization Analysis

![](mixture.png)

![](radviz.png)

![](radviz_zoom.png)

![](plots.png)

## Stability/Volatility of Output Regions Based on Inputs

![](../week8/radviz_sens-region.jpeg)

- sensitivity of specific inputs on some outputs (and their stability/volatility) also seem to heavily depend on the reset of the input configuration  

