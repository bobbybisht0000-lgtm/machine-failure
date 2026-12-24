# Machine Failure Prediction
Predicts machine failure using the AI4I 2020 dataset (synthetic, 10,000 rows, 3.4% failures).

## Result on test data (Random Forest, threshold 0.3)
- Recall: 0.79
- Precision: 0.50
- F1: 0.61

## Run
```
pip install -r requirements.txt
python step4.py
python -m streamlit run app.py
```