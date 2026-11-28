# Improving PGA Prediction with Site-Classification Clusters Derived from Transformed Pseudo-Spectral Acceleration Data

Galdir Reges, Eduardo Ismael Hernández, Éldman Nunes, Paulo N. M. Sampaio, Marcio Fontana, Senior Member, IEEE, and Laura M. Rodríguez Peralta

Abstract— Accurate estimation of Peak Ground Acceleration (PGA) is crucial for assessing the potential destructiveness of seismic events and guiding infrastructure inspection and resource allocation. Most precise PGA forecasting methods depend on local soil data, but such data is often inaccessible due to high costs. Our study introduces an artificial intelligence ensemble approach that improves PGA prediction by using cluster labels, derived from Pseudo-Spectral Acceleration (PSA) data, as a proxy for site classification in the absence of direct soil measurements. Our methodology involved consolidating PSA data from multiple seismic events and three-component recordings into a single representative vector per station using four distinct preprocessing methods: averaging the spectra of the three axes (Three Axis Spectra), averaging only the horizontal components, using only the vertical component, and averaging the Horizontal-to-Vertical Spectral Ratios. Subsequently, we applied k-means clustering to group stations with similar spectral responses and incorporated the resulting cluster labels as new features into six machine learning algorithms. While all PSA-derived cluster types improved model performance, the clusters from the Three Axis Spectra method proved most effective. This approach enabled the Random Forest (RF) model to achieve a 10% decrease in its Root Mean Square Error (RMSE), the most significant gain observed.

Index Terms— Ensemble Machine Learning, Ground Motion Prediction, Soil Properties Proxy, Clustering, Feature Engineering, Pseudo Spectral Acceleration

[^1]

## I. INTRODUCTION

Earthquakes pose substantial hazards to human safety and structural integrity. Accurate estimation of Peak Ground Acceleration (PGA) is crucial for seismic hazard analysis and strategic deployment of inspection resources in vulnerable regions. Traditional ground-motion prediction equations (GMPEs) correlate earthquake magnitude, source-to-site distance, and site soil properties to estimate PGA [1], [2]. However, these models rely on predefined functional forms that can limit their adaptability.

Machine Learning (ML) algorithms offer a more flexible approach by capturing complex patterns in extensive seismic datasets. Recent studies demonstrate ML's superiority over conventional regression methods when sufficient data is available [3], [4]. Deep learning approaches have shown particular promise, with CNNs [5], [6] and Gaussian Process regression [7] accurately estimating PGA.

Despite these advances, a critical challenge remains: local geology significantly influences ground motion through soil layering, surface terrain, and subsurface structures, causing seismic wave amplification and resonance effects. However, detailed site soil information is expensive and often unavailable, limiting both GMPE and ML-based methods. This gap poses substantial risks, potentially leading to underestimated seismic hazards in areas without comprehensive geotechnical data.

Our study addresses this limitation by proposing a novel methodology that leverages the relationship between Pseudo Spectral Acceleration (PSA) and soil characteristics. PSA, derived from earthquake acceleration time series, measures maximum seismic forces on structures and has been shown to correlate with soil layer properties [8], [9]. Previous research successfully used spectral measurements as proxies for site conditions—notably, Zhao et al. [10] and Fukushima et al. [11] employed Horizontal-to-Vertical spectral ratios to enhance site classification in GMPEs, while Esteghamati et al. [12] directly incorporated HVSR vectors into ML models.

Building on this foundation, we hypothesize that clustering sites with similar PSA patterns will effectively identify locations with comparable soil characteristics without direct measurements. Unlike previous approaches that sorted stations into predefined classes or clustered ground motions themselves, our method clusters sites based on their spectral responses, allowing data-driven groupings to emerge. These derived groups then serve as additional features to improve ML-based PGA predictions.

This approach offers practical advantages for locations without permanent seismic stations. Portable devices can collect PSA data from low-intensity daily seismic events, which can then be matched to identified clusters to estimate potential PGA during significant earthquakes. This capability is particularly valuable for infrastructure inspection prioritization and resource allocation in seismic risk mitigation.

The following sections detail our database, methodology (including preprocessing, clustering, and regression techniques), results and discussion, and conclusions with future research directions for advancing PGA prediction in data-limited environments.

## II. Database

This study utilizes data from the RAII-UNAM Strong Motion Network operated by the Institute of Engineering at the National Autonomous University of Mexico, which provides public three-component accelerometric waveforms from identified earthquakes in Mexico since 1964 [13]. The dataset comprises 1,614 PGA records from 148 seismic stations spanning 1985 to 2018, reflecting the period following significant network expansion and modernization [13].

Each record contains earthquake parameters including coordinates, date, magnitude, depth, and offshore indicator, alongside station measurements comprising coordinates, epicentral and hypocentral distances, vertical incidence angle, azimuth, and PGA values. Fig. 1 illustrates the geographic distribution of seismic stations and earthquake epicenters across Mexico, with star colors and sizes indicating earthquake magnitudes. The dataset attributes exhibit varying distributions, with earthquake magnitude, vertical incidence angle, and PGA showing notably skewed patterns as demonstrated in Fig. 2.

![image1.png](Manuscript-v12-IEEE_LAT-assets/image1.png)

Fig. 1. Locations of the dataset seismic stations (black circles) and earthquakes’ epicenters (stars) on the Mexico map. The color and size of the stars indicate the earthquakes’ magnitude.

Analysis of PGA variations reveals critical insights into site-specific effects. Stations located at similar epicentral distances from the same earthquake frequently record substantially different PGA values, as exemplified by the September 12, 2017 earthquake shown in Fig. 3. These variations suggest underlying differences in soil conditions; however, soil information for Mexican seismic stations remains either unavailable or imprecise, necessitating an alternative approach for site characterization.

The dataset additionally includes 1,652 Pseudo Spectral Acceleration (PSA) measurements from the same 148 stations, representing 551 distinct seismic events with three spectra per station per event. While PSA coverage does not encompass all PGA events due to availability constraints, sufficient recordings exist across multiple earthquakes for each station to identify spectral patterns. These PSAs were generated using conventional techniques with 5% critical damping and sampled at 0.005-second intervals from zero to five seconds, yielding 1,000 samples per spectrum.

Most significantly, PSA patterns demonstrate remarkable consistency within individual stations across different earthquakes, despite substantial variation in spectral shapes between stations. Fig. 4 contrasts this phenomenon, displaying PSA recordings from the CALE and ACAD stations across multiple events, where each station maintains its characteristic spectral signature. This observed station-specific consistency in PSA patterns, independent of earthquake characteristics, forms the foundation for our proposed methodology to enhance PGA prediction without explicit soil characterization data.

![image2.png](Manuscript-v12-IEEE_LAT-assets/image2.png)

Fig. 2. Histograms of the main dataset attributes. The solid line indicates the kernel density estimation.

![image3.png](Manuscript-v12-IEEE_LAT-assets/image3.png)

Fig. 3. Several stations located at comparable distances from September 12, 2017, earthquake's epicenter, and positioned close to each other, exhibited notable variations in the recorded peak ground acceleration (PGA).

![image4.png](Manuscript-v12-IEEE_LAT-assets/image4.png)

![image5.png](Manuscript-v12-IEEE_LAT-assets/image5.png)

Fig. 4. This figure shows PSAs from various seismic stations across multiple earthquakes. On the left are the PSAs from the CALE station, and on the right are the PSAs from the ACAD station. There is a notable similarity in shape among the PSAs from the same station.

## III. Methods

To evaluate whether clustering techniques applied to PSA data can improve machine learning-based PGA prediction without ground information, we designed a two-stage methodology. The first stage employs unsupervised clustering on PSA data to generate a data-driven site classification feature. The second stage incorporates this feature into supervised regression models for PGA prediction. Fig. 5 illustrates the complete methodology flow encompassing data treatment, model training, and evaluation phases.

### A. Data treatment

Data preprocessing began with outlier detection and removal using the Local Outlier Factor (LOF) algorithm [14] applied to earthquake magnitude, depth, epicentral and hypocentral distances, vertical incidence angle, azimuth, offshore indicator, and PGA values. The LOF parameters were configured to consider 200 neighbors with a contamination threshold of 0.1%, focusing on removing only data points representing measurement errors rather than genuine extreme events.

Feature engineering addressed the skewed distributions observed in the raw data. The original dataset attributes serving as PGA predictors included earthquake magnitude and depth, seismic station epicentral and hypocentral distances, offshore indicator, incidence angle, and azimuth. Two derived features were created to improve model performance: a magnitude category variable dividing earthquakes into four groups (0-6.08, 6.08-6.5, 6.5-7.2, and >7.2) to enable stratified sampling, and the logarithm of the incidence angle to normalize its distribution.

The core methodological contribution involves generating PSA cluster attributes through unsupervised learning. We evaluated four preprocessing approaches to consolidate multi-dimensional PSA data from three-axis recordings across multiple earthquake events: Three Axis Spectra (averaging PSAs from all three axes), Horizontal Spectra (averaging north-south and east-west PSAs), Vertical Spectra (averaging vertical axis PSAs), and Spectral Ratio (averaging the ratios of horizontal to vertical PSAs, based on the H/V Spectral Ratio methodology [9], [15]). Each approach produced a representative PSA vector per station, which was then scaled using Min-Max normalization. The optimal number of clusters was determined through Silhouette Analysis [16], evaluating cluster quality through both cohesion and separation metrics. Subsequently, k-means clustering was applied to generate station-specific cluster assignments, creating four new categorical features corresponding to each preprocessing method.

![image6.png](Manuscript-v12-IEEE_LAT-assets/image6.png)

Fig. 5. Flowchart of the research methodology aims to evaluate the impact of PSA Cluster attribute on PGA prediction error reduction.

The dataset was split using stratified sampling based on magnitude categories to address the imbalance between low and high-magnitude events, as shown in Fig. 2, allocating 80% for training and 20% for testing. This strategy ensures no event repetition per station across the split. Categorical cluster attributes were encoded using one-hot encoding to preserve their non-ordinal nature, while continuous features were standardized by subtracting the training set mean and scaling to unit variance.

### B. Training Machine Learning Models for Regression

Six regression algorithms were implemented to evaluate PGA prediction performance with and without PSA cluster attributes: Linear Regression (baseline), Polynomial Regression (degree-2), Polynomial ElasticNet Regression (alpha=0.1, l1_ratio=0.5, maximum iterations=100,000), Random Forest, Deep Neural Network, and XGBoost.

Random Forest and XGBoost hyperparameters were both optimized using Optuna's Bayesian optimization framework with 300 trials each, employing 5-fold cross-validation with negative mean squared error as the optimization metric. For Random Forest, the search space included: number of estimators (100-2000), maximum tree depth (3-30), minimum samples split (2-20), minimum samples leaf (1-20), and maximum features ratio (0.1-1.0). For XGBoost, the optimization explored: number of estimators (100-2100), learning rate (10^-4 to 0.3, log scale), maximum tree depth (3-30), subsample ratio (0.1-1.0), column subsample by tree (0.1-1.0), minimum child weight (0-25), gamma regularization (10^-8 to 5, log scale), L1 regularization alpha (0.01-100, log scale), and L2 regularization lambda (0.01-100, log scale). Both algorithms maintained a fixed random state of 42 for reproducibility and utilized parallel processing across all available CPU cores.

The Deep Neural Network architecture was optimized using Keras Tuner, exploring configurations with 2 to 11 hidden layers, neuron counts ranging from 100 to 1800 per layer, learning rates from 10^-4 to 10^-2, optimizers including Adam and Nesterov with 0.9 momentum, and activation functions comprising ReLU and Swish. All hidden layers employed He normal initialization and batch normalization, with Huber loss as the objective function and a single-neuron output layer. Training incorporated early stopping with a patience of 10 epochs monitoring validation loss, using 80% of training data for model fitting and 20% for validation.

Linear and Polynomial Regression models provided baseline performance metrics against which the optimized ensemble and deep learning methods could be evaluated.

### C. Performance Analysis

Model evaluation employed three primary metrics to comprehensively assess prediction quality and reliability. Root Mean Square Error (RMSE) quantified prediction accuracy, R-squared (R²) measured variance explained by the predictors, and 95% confidence intervals established prediction reliability bounds. All models were trained and evaluated under two conditions: using only the base features derived from earthquake and station parameters, and incorporating one of the four PSA cluster attributes as an additional feature.

The test set underwent identical preprocessing, encoding, and standardization procedures as applied to the training data to ensure consistency. Performance metrics were calculated for each model-clustering combination, enabling systematic comparison of the impact of different PSA preprocessing methods on PGA prediction accuracy. This comparative framework allows quantification of the improvement attributable to the proposed PSA clustering methodology versus traditional approaches lacking soil characterization data.

The experimental design ensures reproducibility through explicit specification of all hyperparameters, random seeds for data splitting, and standardized preprocessing pipelines. This systematic approach enables robust evaluation of whether PSA-based site clustering can effectively substitute for unavailable soil information in PGA prediction tasks.

## Iv. Results And Discussion

### A. Data treatment

The LOF algorithm detected two records as outliers, which were removed after analysis due to unreasonable PGA values. The first record, from station PARS (September 21, 1985), was related to a magnitude 7.6 earthquake and registered a PGA of 625.78 cm/s² at an epicentral distance of 164.68 km and a source depth of 17 km. The second, from station SJLL (March 20, 2012), corresponded to a magnitude 7.4 earthquake and recorded a PGA of 1073.51 cm/s² at an epicentral distance of 43.81 km and a source depth of 16 km. After removing these two records, the final dataset contained 1,612 entries.

Following outlier removal, feature engineering methods were employed. The magnitude category attribute divided earthquakes into four groups with 446, 415, 407, and 344 records respectively. The logarithm of the incidence angle was created to normalize its distribution, as observed in Fig. 2..

#### PSA Preprocessing and Clustering

The PSA preprocessing generated a vector of values for each station using four methods. Fig. 6 shows these results, with the Spectral Ratio method (Fig. 6a) presenting more significant visual distinction among vectors.

![image7.png](Manuscript-v12-IEEE_LAT-assets/image7.png)

Fig. 6. Vectors of values generated for each station for each cluster preprocessing method: (a) Spectral Ratio; (b) Three Axis Spectra; (c) Horizontal Spectra; (d) Vertical Spectra.

Silhouette analysis determined the optimal k value for k-means clustering. Fig. 7 illustrates this analysis for Three Axis Spectra vectors. Although k=2 yielded the highest mean silhouette score, k=4 was selected for all preprocessed PSA vectors as it minimized samples with negative silhouette scores across all methods. Negative values suggest potential misclassifications where samples are closer to neighboring clusters than their own, making their minimization critical for model robustness.

![image8.png](Manuscript-v12-IEEE_LAT-assets/image8.png)

Fig. 7. Silhouette Visualization Score from the Three Axis Spectra clustering.

Fig. 8 to Fig. 11 display the k-means clustering results. Three Axis Spectra clusters (Fig. 8) show cluster 0 with higher internal similarity than cluster 2. Surprisingly, Spectral Ratio clusters (Fig. 9) exhibited less internal similarity than expected from Fig. 6. Both Horizontal (Fig. 10) and Vertical Spectra (Fig. 11) clusters demonstrated better internal similarity than Spectral Ratio.

After clustering, each station's cluster values for each PSA preprocessing method were associated with PGA records, creating four new categorical attributes. The stratified split allocated 323 records (20%) to testing and 1,289 (80%) to training.

![image9.png](Manuscript-v12-IEEE_LAT-assets/image9.png)

Fig. 8. K-means clustering results from vectors of Three Axis Spectra.

![image10.png](Manuscript-v12-IEEE_LAT-assets/image10.png)

Fig. 9. K-means clustering results from vectors of Spectral Ratio.

![image11.png](Manuscript-v12-IEEE_LAT-assets/image11.png)

Fig. 10. K-means clustering results from vectors of Horizontal Spectra.

![image12.png](Manuscript-v12-IEEE_LAT-assets/image12.png)

Fig. 11. K-means clustering results from vectors of Vertical Spectra.

#### Split, encoding, and Standardizing

After the data treatment processing, the data were split into training and testing sets. Out of the 1612 records, 20%, or 323 records, were placed in the testing set by the stratified split. The remaining 1289 records were placed in the training set. The training data were encoded and standardized as described in the methods section.

### B. Training Machine Learning Models for Regression

This work employed six machine learning models with five different PSA cluster attributes (none, Spectral Ratio, Three Axis Spectra, Horizontal Spectra, and Vertical Spectra), totaling 30 fitted models.

Linear regression, polynomial regression, and ElasticNet polynomial regression used the parameters described in the methods section. For RF, grid search determined optimal parameters of 900 estimators with 0.1 maximum features. Keras Tuner identified the DNN's optimal architecture: five hidden layers with 1,583 neurons each, Swish activation, 0.00066 learning rate, and Nesterov optimizer. Optuna optimization for XGBoost yielded 261 estimators, 0.04 learning rate, maximum depth of 7, subsample rate of 0.38, minimum child weight of 12, gamma of 3.89, and regularization values of 0.05 (alpha) and 0.57 (lambda).

### C. Performance Analysis

To assess performance comparatively, trained models predicted PGA values on the standardized test dataset. Table I presents baseline results without PSA clusters, showing Random Forest achieving the best RMSE (34.82 cm/s²), highest R², and most favorable CI bounds. XGBoost followed closely (34.89 cm/s²), while Linear Regression recorded the highest RMSE (46.41 cm/s²).

Fig. 12 illustrates the correlation between predicted and actual values on a logarithmic scale. Random Forest demonstrated highest accuracy with lower sample spread and R² of 0.7, showing more consistency than XGBoost despite similar R² values.

Table I. Predictive power evaluation of models trained with different PSA preprocessing methods.

| PSA Clustering | Algorithm | RMSE (cm/s<sup>2</sup>) | R<sup>2</sup> | 95% CI Lower Bound (cm/s<sup>2</sup>) | 95% CI Upper Bound (cm/s<sup>2</sup>) |
| --- | --- | --- | --- | --- | --- |
| None | Deep Neural Network | 37.87 | 0.64 | 25.11 | 47.30 |
| None | Linear Regression | 46.41 | 0.46 | 34.97 | 55.55 |
| None | Polynomial ElasticNet | 41.99 | 0.56 | 31.23 | 50.52 |
| None | Polynomial Regression | 40.32 | 0.59 | 29.41 | 48.85 |
| None | Random Forest | 34.82 | 0.70 | 26.60 | 41.45 |
| None | XGBoost | 34.89 | 0.70 | 27.51 | 40.96 |
|  | Median | 39.10 | 0.62 | 28.46 | 48.08 |

![image13.png](Manuscript-v12-IEEE_LAT-assets/image13.png)

Fig. 12. Measured versus predicted PGA values without using PSA cluster attribute.

Table II shows predictions using PSA cluster attributes. The lowest RMSE (31.19 cm/s²) occurred with Three Axis Spectra and RF—significantly lower than without PSA clusters. This configuration also achieved better R², lower bound, and upper bound metrics. Horizontal Spectra with RF achieved the second-lowest RMSE (31.87 cm/s²), also improving over baseline.

Fig. 13 presents predicted versus actual values using Three Axis Spectra clusters, with RF showing the lowest sample spread and highest R² (0.76).

While Spectral Ratio produced the worst median metrics (41.17 cm/s² RMSE in Table II), all other PSA cluster attributes improved median RMSE. Three Axis Spectra achieved the best median RMSE overall.

Table II. Predictive power evaluation of models trained with PSA labels from different preprocessing methods.

| PSA Clustering Preprocessing | Algorithm | RMSE (cm/s<sup>2</sup>) | R<sup>2</sup> | 95% CI Lower Bound (cm/s<sup>2</sup>) | 95% CI Upper Bound (cm/s<sup>2</sup>) |
| --- | --- | --- | --- | --- | --- |
| Spectral Ratio | Deep Neural Network | 40.91 | 0.58 | 28.27 | 50.48 |
| Spectral Ratio | Linear Regression | 46.19 | 0.47 | 34.49 | 55.48 |
| Spectral Ratio | Polynomial ElasticNet | 41.42 | 0.57 | 30.32 | 50.12 |
| Spectral Ratio | Polynomial Regression | 42.74 | 0.54 | 30.22 | 52.35 |
| Spectral Ratio | Random Forest | 40.68 | 0.59 | 29.77 | 49.23 |
| Spectral Ratio | XGBoost | 33.94 | 0.71 | 24.68 | 41.16 |
|  | Median | 41.17 | 0.58 | 29.99 | 50.30 |
| Three Axis Spectra | Deep Neural Network | 34.36 | 0.70 | 22.64 | 42.99 |
| Three Axis Spectra | Linear Regression | 45.86 | 0.47 | 34.53 | 54.90 |
| Three Axis Spectra | Polynomial ElasticNet | 40.14 | 0.60 | 29.96 | 48.22 |
| Three Axis Spectra | Polynomial Regression | 38.27 | 0.63 | 27.91 | 46.38 |
| Three Axis Spectra | Random Forest | 31.19 | 0.76 | 23.93 | 37.05 |
| Three Axis Spectra | XGBoost | 33.75 | 0.71 | 26.24 | 39.87 |
|  | Median | 36.32 | 0.67 | 27.08 | 44.69 |
| Horizontal Spectra | Deep Neural Network | 37.63 | 0.65 | 24.82 | 47.08 |
| Horizontal Spectra | Linear Regression | 46.05 | 0.47 | 34.88 | 54.99 |
| Horizontal Spectra | Polynomial ElasticNet | 39.69 | 0.61 | 30.13 | 47.36 |
| Horizontal Spectra | Polynomial Regression | 38.95 | 0.62 | 29.00 | 46.84 |
| Horizontal Spectra | Random Forest | 31.87 | 0.75 | 24.90 | 37.57 |
| Horizontal Spectra | XGBoost | 34.40 | 0.70 | 26.55 | 40.76 |
|  | Median | 38.29 | 0.64 | 27.78 | 46.96 |
| Vertical Spectra | Deep Neural Network | 35.98 | 0.68 | 23.48 | 45.14 |
| Vertical Spectra | Linear Regression | 45.38 | 0.48 | 34.14 | 54.35 |
| Vertical Spectra | Polynomial ElasticNet | 38.81 | 0.62 | 28.85 | 46.69 |
| Vertical Spectra | Polynomial Regression | 37.62 | 0.65 | 27.47 | 45.56 |
| Vertical Spectra | Random Forest | 33.76 | 0.71 | 25.70 | 40.25 |
| Vertical Spectra | XGBoost | 33.81 | 0.71 | 25.61 | 40.38 |
|  | Median | 36.80 | 0.67 | 26.59 | 45.35 |

![image14.png](Manuscript-v12-IEEE_LAT-assets/image14.png)

Fig. 13. Measured versus predicted PGA values using Three Axis Spectra cluster attribute.

#### Comparative Analysis

Although RF and XGBoost showed nearly identical baseline performance (34.82 vs. 34.89 cm/s²), the inclusion of PSA clusters highlighted the superiority of both the RF model and the proposed Three Axis Spectra preprocessing. For instance, while the Spectral Ratio clusters—based on prior research methods—modestly improved XGBoost's RMSE to 33.94 cm/s², the Three Axis Spectra clusters yielded a far greater impact. They reduced RF's error significantly to 31.19 cm/s², while XGBoost reached 33.75 cm/s². A plausible explanation for RF's enhanced superiority is its bagging method. By averaging many decision trees, this technique likely mitigated the variability from the rich features provided by the three-axis data. The R² increase from 0.70 to 0.76 indicates that the model better explained PGA variance after cluster inclusion.

Fig. 14 maps seismic stations colored by Three Axis Spectra clusters. Cluster 2 stations concentrate near southern coasts, potentially linked to softer sedimentary soils affecting seismic behavior. Cluster 1's inland distribution may correspond to stiffer soil profiles or surficial bedrock. Though requiring geotechnical validation, this spatial distribution supports our premise that PSA clusters proxy site conditions.

Fig. 15 demonstrates practical significance: for identical earthquake parameters at 179 km epicentral distance, PGA predictions range from 17-26 cm/s² depending on Three Axis Spectra cluster, emphasizing the importance of knowing location-specific PSA clusters.

![image15.png](Manuscript-v12-IEEE_LAT-assets/image15.png)

Fig. 14. Locations of the dataset seismic stations in the Mexico map. The color of the circles indicates the Three Axis Spectra cluster of each station.

![image16.png](Manuscript-v12-IEEE_LAT-assets/image16.png)

Fig. 15. PGA predicted for each cluster of the Three Axis Spectra at a location for a hypothetical earthquake.

## V. Conclusions And Perspectives

This study successfully developed and validated a novel two-stage machine learning methodology addressing PGA prediction challenges in regions lacking soil data. By demonstrating that PSA-derived clusters effectively proxy soil characteristics, we significantly improved prediction accuracy.

Our comprehensive evaluation revealed that Three Axis Spectra preprocessing was particularly effective during clustering. The four identified groups may characterize distinct soil behaviors at recording locations, providing a foundation for soil classification in Mexico.

All tested models improved when incorporating PSA-derived clusters, validating our hypothesis. Random Forest emerged as the best performer, achieving 31.19 cm/s² RMSE and 0.76 R² with Three Axis Spectra clusters—an 10% improvement over baseline. Vertical Spectra preprocessing, while not providing the lowest RMSE, achieved the lowest median RMSE across all models, suggesting its information is more accessible to simpler models.

Limitations: Dataset size and diversity may limit generalizability. Geographic specificity to Mexico requires validation elsewhere. Earthquake prediction uncertainties were not fully quantified.

Future Directions: Research should explore advanced clustering algorithms, analyze soil-PSA relationships, implement ensemble methods, quantify prediction uncertainty, and validate the methodology in other geographic regions to assess adaptability and universal applicability.

## Acknowledgments

The authors would like to acknowledge the Red Acelerográfica del Instituto de Ingeniería (RAII) and the National Autonomous University of Mexico (UNAM) for providing seismic records.

The authors used ChatGPT and Claude artificial intelligence tools to enhance language and readability during the preparation of this work. The authors subsequently reviewed and edited the content as necessary and accept full responsibility for the final publication.

## References

[1] D. M. Boore and G. M. Atkinson, “Ground-motion prediction equations for the average horizontal component of PGA, PGV, and 5%-damped PSA at spectral periods between 0.01 s and 10.0 s,” Earthquake Spectra, vol. 24, no. 1, pp. 99–138, 2008, doi: 10.1193/1.2830434.

[2] A. H. Gandomi, A. H. Alavi, M. Mousavi, and S. M. Tabatabaei, “A hybrid computational approach to derive new ground-motion prediction equations,” Eng Appl Artif Intell, vol. 24, no. 4, pp. 717–732, Jun. 2011, doi: 10.1016/j.engappai.2011.01.005.

[3] F. Khosravikia and P. Clayton, “Machine learning in ground motion prediction,” Comput Geosci, vol. 148, Mar. 2021, doi: 10.1016/j.cageo.2021.104700.

[4] P. Mandal and P. Mandal, “Peak ground acceleration prediction using supervised machine learning algorithm for the seismically hazardous Kachchh rift zone, Gujarat, India,” Natural Hazards, vol. 120, no. 2, pp. 1821–1840, Jan. 2024, doi: 10.1007/s11069-023-06257-7.

[5] D. Jozinović, A. Lomax, I. Štajduhar, and A. Michelini, “Rapid prediction of earthquake ground shaking intensity using raw waveform data and a convolutional neural network,” Geophys J Int, vol. 222, no. 2, pp. 1379–1389, 2021, doi: 10.1093/GJI/GGAA233.

[6] Y. J. Chiang, T. L. Chin, and D. Y. Chen, “Neural Network-Based Strong Motion Prediction for On-Site Earthquake Early Warning,” Sensors, vol. 22, no. 3, Feb. 2022, doi: 10.3390/s22030704.

[7] F. Mori et al., “Ground motion prediction maps using seismic-microzonation data and machine learning,” Natural Hazards and Earth System Sciences, vol. 22, no. 3, pp. 947–966, Mar. 2022, doi: 10.5194/nhess-22-947-2022.

[8] P. Anbazhagan, K. N. Srilakshmi, K. Bajaj, S. S. R. Moustafa, and N. S. N. Al-Arifi, “Determination of seismic site classification of seismic recording stations in the Himalayan region using HVSR method,” Soil Dynamics and Earthquake Engineering, vol. 116, pp. 304–316, Jan. 2019, doi: 10.1016/j.soildyn.2018.10.023.

[9] A. Macau, B. Benjumea, A. Gabàs, S. Figueras, and M. Vilà, “The Effect of Shallow Quaternary Deposits on the Shape of the H/V Spectral Ratio,” Jan. 01, 2015, Kluwer Academic Publishers. doi: 10.1007/s10712-014-9305-z.

[10] J. X. Zhao et al., “An empirical site-classification method for strong-motion stations in Japan using H/V response spectral ratio,” Bulletin of the Seismological Society of America, vol. 96, no. 3, pp. 914–925, Jun. 2006, doi: 10.1785/0120050124.

[11] Y. Fukushima, L. F. Bonilla, O. Scotti, and J. Douglas, “Site Classification Using Horizontal-to-vertical Response Spectral Ratios and its Impact when Deriving Empirical Ground-motion Prediction Equations,” Journal of Earthquake Engineering, vol. 11, no. 5, pp. 712–724, Oct. 2007, doi: 10.1080/13632460701457116.

[12] M. Z. Esteghamati, A. R. Kottke, and A. Rodriguez-Marek, “A Data-Driven Approach to Evaluate Site Amplification of Ground-Motion Models Using Vector Proxies Derived from Horizontal-to-Vertical Spectral Ratios,” Bulletin of the Seismological Society of America, vol. 112, no. 6, pp. 3001–3015, Dec. 2022, doi: 10.1785/0120220106.

[13] Institute of Engineering UNAM, “IIUNAM’s Strong Motion Network (RAII-UNAM).” Accessed: Sep. 10, 2024. [Online]. Available: https://aplicaciones.iingen.unam.mx/AcelerogramasRSM/Inicio.aspx

[14] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, “LOF: Identifying Density-Based Local Outliers,” in ACM SIGMOD 2000 Int. Conf. On Management of Data, 2000. doi: https://doi.org/10.1145/335191.335388.

[15] J. Lermo and F. J. Chivez-Garcfa, “Site effect evaluation using spectral ratios with only one station,” Bulletin of the Seismological Society of America, vol. 83, no. 5, pp. 1574–1594, 1993, [Online]. Available: http://pubs.geoscienceworld.org/ssa/bssa/article-pdf/83/5/1574/5693196/bssa0830051574.pdf

[16] P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” J Comput Appl Math, vol. 20, no. C, 1987, doi: 10.1016/0377-0427(87)90125-7.

![image17.jpeg](Manuscript-v12-IEEE_LAT-assets/image17.jpeg) Galdir Damasceno Reges Junior holds a bachelor's degree in Information Systems from Salvador University (UNIFACS - Brazil), a master's degree and a Ph.D. in Mechatronics from Federal University of Bahia (UFBA - Brazil) with a focus on data science. He was a professor and researcher at UNIFACS and UFBA. He currently works as a researcher at UFBA on projects for Petrobras (Brazil) and as an Artificial Intelligence Architect for Banco do Brazil.

![image18.png](Manuscript-v12-IEEE_LAT-assets/image18.png) Eduardo Ismael Hernández holds a degree from holds a degree in Civil Engineering from the Apizaco Institute of Technology (Mexico), and Master’s and Ph.D. in Civil Engineering from Institute of Technology Autonomous University of México (UNAM - Mexico). He is a research professor at the Faculty of Civil Engineering at Universidad Popular Autónoma del Estado de Puebla (UPAEP - Mexico), specializing in infrastructure safety and resilience. He is currently involved in developing and implementing UPAEP's graduate program in Construction Risk Engineering.

![image19.png](Manuscript-v12-IEEE_LAT-assets/image19.png) Éldman de Oliveira Nunes has a PhD and MSc Degree in Computer Science from the Fluminense Federal University (UFF, Brazil). He is Assistant Professor in the Lato Sensu Postgraduate Program - BigData/IA at SENAI/CIMATEC. His research interests include Artificial Intelligence, Data Science, Computer Vision and Image Processing.

![image20.png](Manuscript-v12-IEEE_LAT-assets/image20.png) Paulo Nazareno Maia Sampaio holds a PhD in Informatics and Telecommunications from Université Paul Sabatier (Toulouse III), France, where he also conducted his doctoral research at LAAS-CNRS. He has contributed to several research and development projects, publishing his findings in international conferences and scientific journals. His work focuses on developing solutions for sustainable cities through communication network optimization, designing multimedia and virtual/augmented reality systems, and studying cybersecurity issues.

![image21.jpeg](Manuscript-v12-IEEE_LAT-assets/image21.jpeg) Marcio Fontana holds a bachelor's degree in Electrical Engineering from the State University of Santa Catarina (UDESC - Brazil), a master's degree in Electrical Engineering from the Federal University of Paraíba (UFPB - Brazil), and a Ph.D. in Electrical Engineering from the State University of Campinas (UNICAMP- Brazil), with postdoctoral research at Georgetown University (Washington, DC - USA). He is currently a Full Professor at the Federal University of Bahia (UFBA - Brazil). He has experience in Electrical Engineering, with emphasis on nanostructured materials, device modeling, industrial automation, and engineering education.

![image22.jpeg](Manuscript-v12-IEEE_LAT-assets/image22.jpeg) Laura Margarita Rodríguez Peralta holds a Bachelor’s degree in Computer Science from BUAP and a Master’s in Computer Science from UDLAP (Mexico). She obtained her DEA in Telecommunications and Systems from Joseph Fourier University (France) and her Ph.D. in Computer Science and Telecommunications from INPT (France). She is a professor and researcher at the University of Madeira (Portugal), the University of Salvador (Brazil), and UPAEP (Mexico), where she directed the Faculty of Information Technologies. She has published extensively and participates in research projects, focusing on IoT, cybersecurity, and computer networks.

[^1]: Galdir Reges and Marcio Fontana are with the Federal University of Bahia (UFBA), Brazil (emails: galdir.junior@ufba.br and mfontana@ufba.br).

    Eduardo I. Hernandez, Eldman Nunes, Paulo N. M. Sampaio and Laura M. Rodríguez Peralta are with Popular Autonomous University of the State of Puebla (UPAEP), Mexico.
