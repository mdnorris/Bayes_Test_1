# Bayesian Hierarchical Pricing Model

Models Spanish train ticket prices with PyMC3, moving from a single distribution to a hierarchical model that shares information across train types.

This is a learning project, adapted with small changes from published example code.

## Models

1. **Single Gaussian:** one mean and spread for all prices, checked with posterior predictive sampling.
2. **Fare comparison:** separate means by fare type, compared using Cohen's d and probability of superiority.
3. **Hierarchical regression:** an intercept and fare slope for each train type, drawn from shared distributions.

## Data

`renfe_small.csv` holds 25,798 ticket listings for trips from April to July 2019, across 16 train types. About 12% have no price, and the script fills these with the average for the same fare type.

## Running it

```bash
pip install -r requirements.txt
python train_modeling.py
```

The code uses PyMC3, which has since been replaced by PyMC, so it needs an older Python environment.

## Limitation

The hierarchical model treats fare type as a number from 1 to 6, which assumes equal steps between fares. Separate effects for each fare would be a better fit.

**Stack:** Python, PyMC3, ArviZ, pandas
