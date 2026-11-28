# EstateIQ — Real Estate Management Using Deep Learning
Runnable local academic prototype. Python 3.10+.

## Start
```
python -m venv .venv
```
Windows: `.venv\Scripts\activate` ; macOS/Linux: `source .venv/bin/activate`
```
pip install -r requirements.txt
streamlit run app.py
```
Register, log in, add listings, search, predict, save and inspect analytics. To promote a registered user locally, run Python from the project directory: `import sqlite3; c=sqlite3.connect('estate.db'); c.execute("UPDATE users SET role='admin' WHERE name=?", ('YOUR_USERNAME',)); c.commit()`.

## Dataset
By default, 2500 reproducible synthetic records are generated. They are NOT historical transactions. For real evaluation, place `properties.csv` next to app.py with columns location,property_type,furnishing,area,bedrooms,bathrooms,age,parking,price. Area is sqft, price is INR lakh, parking is 0/1. Restart after replacing data. Use a single region and verify data provenance. No real-market accuracy is claimed.

## Model
Scikit-learn MLP with 128/64/32 ReLU hidden units, Adam, linear output and early stopping; held-out 20% test set, internal validation from training data. Compare linear regression, random forest and gradient boosting using MAE/MSE/RMSE/R2. Content-based recommendation uses cosine similarity on encoded features and a budget filter. Models are trained and cached at startup.

## Scope and limitations
This prototype uses Streamlit rather than separate React/FastAPI and scikit-learn rather than Keras to simplify setup. SQLite is local storage. No collaborative filtering, interaction tracking, amenities, availability workflow, admin user editing, persistent model export or production deployment. No historical trend chart without dated data. Do not use demo estimates for transactions. Runtime integration has not been verified in a browser.
