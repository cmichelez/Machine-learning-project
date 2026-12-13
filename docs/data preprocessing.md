# Data preprocessing

## Initial inspection
- Shape of the dataset: [129880 rows] x [22 columns]
- Column types: [numeric / categorical / boolean].
- Target variable: satisfaction, distribution [X% / Y%].

## Missing values
- We checked every column: **only one column** (Arrival Delay in Minutes) contained missing values, about 393 rows.
- Question we asked: *does it change anything if we simply drop those rows?*
- How we checked: we compared the distributions of the other variables and of the target (satisfaction rate, type of travel, class...) between the full dataset and the dataset without the incomplete rows. Though we did do this, this analysis was done on an old notebook before we created the preprocessing function, though we discussed it extensively in class with one of our professors (Jean-Baptiste Aujogue), therefore he might remember this.
- Conclusion: The distributions were practically identical, so dropping the rows does not bias the data and we removed them (393 rows, 0.3%), leaving 129,487 rows.

## Categorical variables
- Numericalised multiple variables with encoding, as they would simplify our calculations. These variables include Gender, Class, etc (all can be seen in the preprocessing function).


## Validation split
- We used the last 26,000 rows of the cleaned data as the validation set and the first 103,487 rows for training, following the file order with the lab's split function (no shuffling, no rebalancing).
- Why: this keeps the validation set untouched by any training or tuning, so the comparison between models is fair.
- Check: the validation set is still representative of the training set: 43.9% satisfied vs 43.3%, 69.5% business travel vs 69.0%, similar class mix.
- A smaller training set (the first 20,000 rows) is used for quick experiments and for the grid searches.

## Creation of the function
- When discussing the preprocessing with our teacher Mr Aujogue, he recommeneded turning it into a function to avoid too many cells for each notebook.
- To create the function, we simply changed the same things and filtered the same variables and columns without observing the changes for each change, like we had in the original notebook.
