# Pakistan Used Car Price Prediction

Predicts the asking price of used cars in Pakistan with a small neural network. It covers the full path from raw listings to an evaluated model.

## Data

2,938 car listings from June 2025, with mileage, model year, engine capacity, fuel type, transmission, body type, color, assembly, registration city and location. After cleaning, 2,871 rows and 30 features remain.

## Approach

1. **Cleaning** ([data-preprocessing.ipynb](data-preprocessing.ipynb)): converts prices in lacs and crore to rupees, strips units, drops listings without a price and turns the model year into the car's age.
2. **Encoding:** one-hot encodes the most common categories of each text column.
3. **Training** ([neural-network-training.ipynb](neural-network-training.ipynb)): a Keras network with 64 and 32 unit hidden layers, on standardized features with an 80/20 split.

## Results on the test set

| Metric | Value |
| :-- | :-- |
| R² | 0.49 |
| Mean absolute error | PKR 1.35 million |

The model explains about half of the variation in price. The car's make and model are dropped with the listing title during cleaning, so adding them back is the clearest next improvement. Predicting the log of the price should also help with very expensive cars.

## Run it

```bash
git clone https://github.com/MujtabaAhmad21/pakistan-used-car-price-prediction.git
cd pakistan-used-car-price-prediction
pip install pandas numpy scikit-learn tensorflow matplotlib jupyter
jupyter notebook
```

Run `data-preprocessing.ipynb` first, then `neural-network-training.ipynb`.
