import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request
from flask_sqlalchemy import SQLAlchemy
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# --- 1. SQL DATABASE CONFIGURATION ---
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'sales.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# SQL Table Structure
class SaleRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(100))
    revenue = db.Column(db.Float)
    prediction = db.Column(db.Float)

# Database file create karna
with app.app_context():
    db.create_all()

# --- 2. MACHINE LEARNING LOGIC ---
def predict_future_sales(df):
    # Din ko numbers mein convert karna (0, 1, 2...)
    df['Day_Index'] = np.arange(len(df))
    X = df[['Day_Index']] # Features
    y = df['Sales']       # Target
    
    # Linear Regression Model
    model = LinearRegression()
    model.fit(X, y)
    
    # Agle din (next index) ki prediction
    next_day = np.array([[len(df)]])
    prediction = model.predict(next_day)[0]
    return float(prediction)

# --- 3. ROUTES (BACKEND) ---
@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    
    if request.method == 'POST':
        file = request.files.get('file')
        
        if file and file.filename.endswith('.csv'):
            # CSV Read karna
            df = pd.read_csv(file)
            
            # 1. Basic Analysis (Pandas)
            total_rev = float(df['Sales'].sum())
            avg_prof = float(df['Profit'].mean())
            
            # 2. ML Prediction
            future_val = predict_future_sales(df)
            
            # 3. SQL mein Save karna
            new_data = SaleRecord(
                filename=file.filename,
                revenue=total_rev,
                prediction=future_val
            )
            db.session.add(new_data)
            db.session.commit()
            
            result = {
                'total_sales': total_rev,
                'avg_profit': avg_prof,
                'next_sales': round(future_val, 2)
            }
            
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)