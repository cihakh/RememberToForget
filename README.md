# RememberToForget
Repository for code utilized in the paper ''Remember To Forget: Balancing retention and clearance in working memory'' by Heather L Cihak and Zachary P Kilpatrick [on bioarxiv: https://doi.org/10.64898/2026.11.28.769887]. These sample scripts/notebooks describe how the simulations were run, theory was calculated, and figure panels generated. 

# System and files
The code was run on MacOS 26 on computers with Apple M1 and M4 chips. Python3 was utilized for all code which is presented in Jupyter Notebook files. 
The model code and functions are located in the file ''remember_to_forget_model_functions''. Sample Figure 1-5 panels can be found in the notebook ''StationaryProfilesAndOptimalForgetting''. Sample Figure 6-10 panels are found in the ''SerialDependence'' notebook. Folders contain txt files of stored simulation results and vectors. 

## Files per figure
Files read in to generate figures are stored within the associated folder (the exception to this rule is the processed data which is in the main branch). The commands to read int he files are listed in the notebooks, should changes to the paths be required locate the point in question and alter the path as needed. 

## Figure 4 Notes
Figure 4 can only be partially reproduced since the files containing the 1000 simulations time series is too large for upload to GitHub. The code run for the simulations is demonstrated for one simulation. Once the paper is reviewed we anticipate archiving the complete notebooks on Zenodo or another suggested platform that will be noted in any updated/revised versions of the article.

# Where did this Data Come from?
No new empirical data were generated for this study. The behavioral data of Pascucci et al. (2019)
635
used for comparison are publicly available at https://doi.org/10.5281/zenodo.2544946.
Raw experimental data from ''Pascucci D, Mancuso G, Santandrea E, Della Libera C, Plomp G, Chelazzi L. Laws of concatenated perception:
Vision goes for novelty, decisions for perseverance. PLoS biology. 2019; 17(3):e3000144.'' Please copy raw data for experiments 1 and 3 from the open source data to process. The processed data we generated is present in this repository in the main branch.

Packages utilized are listed in the preambles of the files. 

# Acknowledgements/Notes
Thank you to all who have created python packages, examples, and open source code utilized in this work. I am most definitely not a software engineer, but with every project and search I am ever grateful for the work others have shared that has helped me improve over the years. Here's to many more years of continued improvement.

