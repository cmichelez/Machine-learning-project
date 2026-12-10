# Data preprocessing

## Initial inspection
- Shape of the dataset: [129880 rows] x [22 columns]
- Column types: [numeric / categorical / boolean].
- Target variable: satisfaction, distribution [X% / Y%].

## Missing values
- We checked every column: **only one column** (Arrival Delay in Minutes) contained missing values, about 393 rows.
- Question we asked: *does it change anything if we simply drop those rows?*
- How we checked: we compared the distributions of the other variables and of the target (satisfaction rate, type of travel, class...) between the full dataset and the dataset without the incomplete rows. Though we did do this, this analysis was done on an old notebook before we created the preprocessing function, though we discussed it extensively in class with one of our professors (Jean-Baptiste Aujogue), therefore he might remember this.
- Conclusion: The distributions were practically identical, so dropping the rows does not bias the data and we removed them / OR we kept them and filled the values with the median/mean, keeping a flag column to track which values were filled.

## Categorical variables
- Numericalised multiple variables with encoding, as they would simplify our calculations. These variables include Gender, Class, etc (all can be seen in the preprocessing function).


## Validation split
- We built a validation set **balanced on satisfaction and on other variables such as type of travel**, and trained on the remaining data. To do this, we used the methods used in the labs Jean Savinien had taught us. 
- Why: so that the validation score is not driven by one over-represented group, and so that the comparison between models is fair.
- Sizes : We used sizes similar to the ones Jean Savinien had done himself.

## Creation of the function
- When discussing the preprocessing with our teacher Mr Aujogue, he recommeneded turning it into a function to avoid too many cells for each notebook.
- To create the function, we simply changed the same things and filtered the same variables and columns without observing the changes for each change, like we had in the original notebook.
