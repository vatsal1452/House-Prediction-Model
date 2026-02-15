from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
import pickle
import numpy as np
import pandas as pd
import uvicorn
from typing import Optional

# Lazy model loader to avoid heavy work at import time
model = None

def get_model():
    """Load and cache the model on first use."""
    global model
    if model is None:
        try:
            with open('house_price_model.pkl', 'rb') as f:
                model = pickle.load(f)
        except Exception:
            try:
                import joblib
                model = joblib.load('house_price_model.pkl')
            except FileNotFoundError:
                raise RuntimeError("Model file 'house_price_model.pkl' not found. Please place it in the project root.")
            except Exception as e:
                raise RuntimeError(f"Failed to load model: {e}")
    return model

# Load Data
data = pd.read_csv('train.csv')

# FastAPI App
app = FastAPI(
    title="🏠 House Price Prediction API",
    description="ML model API for house price predictions",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Model
class HouseData(BaseModel):
    """Accept 60 features for the model (one-hot encoded).
    
    Provide as a list of 60 floats in the order expected by the trained model.
    Example: [2000.0, 3, 2.0, 2, 1995, 7, 8000.0, 0.0, 1, 0, 1, 0, ...]
    """
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": [2000.0, 3, 2.0, 2, 1995, 7, 8000.0, 0.0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            }
        }
    )
    features: list[float]

# Response Model
class PredictionResponse(BaseModel):
    predicted_price: float
    price_per_sqft: float
    market_difference_percent: float
    confidence: str

# Health Check
@app.get("/", tags=["Health"])
def health_check():
    return {
        "status": "✅ API Running",
        "model": "House Price Prediction",
        "version": "1.0.0"
    }

# Predict Endpoint
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_price(house: HouseData):
    """
    Predict house price based on 60 one-hot encoded features.
    
    Provide exactly 60 features as a list of floats.
    """
    try:
        # Validate feature count
        if len(house.features) != 60:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 60 features, received {len(house.features)}. Please provide all 60 features as a list."
            )
        
        # Prepare input
        input_features = np.array([house.features])
        
        # Predict
        m = get_model()
        predicted_price = m.predict(input_features)[0]
        
        # Estimate price per sqft (use first feature as proxy for living_area)
        estimated_living_area = max(house.features[0], 1)
        price_per_sqft = predicted_price / estimated_living_area
        
        # Market comparison
        avg_price = data['SalePrice'].mean()
        market_diff = ((predicted_price - avg_price) / avg_price) * 100
        
        # Confidence
        confidence = "High"
        
        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            price_per_sqft=round(price_per_sqft, 2),
            market_difference_percent=round(market_diff, 2),
            confidence=confidence
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Stats Endpoint
@app.get("/stats", tags=["Statistics"])
def get_stats():
    """Get dataset statistics"""
    try:
        return {
            "total_houses": int(len(data)),
            "avg_price": round(data['SalePrice'].mean(), 2),
            "median_price": round(data['SalePrice'].median(), 2),
            "min_price": round(data['SalePrice'].min(), 2),
            "max_price": round(data['SalePrice'].max(), 2),
            "avg_living_area": round(data['GrLivArea'].mean(), 2),
            "avg_bedrooms": round(data['BedroomAbvGr'].mean(), 2),
            "avg_bathrooms": round((data['FullBath'].mean() + data['HalfBath'].mean()/2), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Top Features Endpoint
@app.get("/features", tags=["Analysis"])
def get_top_features():
    """Get top 5 features affecting price"""
    try:
        cols = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'OverallQual', 'YearBuilt', 'GarageArea', 'SalePrice']
        corr = data[cols].corr()['SalePrice'].drop('SalePrice').abs().sort_values(ascending=False).head(5)
        
        return {
            "top_features": corr.to_dict()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get('/model-info', tags=["Analysis"])
def model_info():
    """Return basic info about the loaded model (expected feature count)."""
    try:
        m = get_model()
        info = {
            'model_type': type(m).__name__,
            'n_features_in': getattr(m, 'n_features_in_', None)
        }
        # try to include any stored feature names if present
        if hasattr(m, 'feature_names_in_'):
            info['feature_names_in'] = list(getattr(m, 'feature_names_in_'))
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Price Range Endpoint
@app.post("/price-range", tags=["Prediction"])
def get_price_range(house: HouseData):
    """Get estimated price range (±15% variance)"""
    try:
        if len(house.features) != 60:
            raise HTTPException(status_code=400, detail=f"Expected 60 features, received {len(house.features)}")
        
        input_features = np.array([house.features])
        m = get_model()
        predicted_price = m.predict(input_features)[0]
        variance = predicted_price * 0.15
        
        return {
            "low_estimate": round(predicted_price - variance, 2),
            "mid_estimate": round(predicted_price, 2),
            "high_estimate": round(predicted_price + variance, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Batch Prediction Endpoint
@app.post("/batch-predict", tags=["Prediction"])
def batch_predict(houses: list[HouseData]):
    """Predict prices for multiple houses (each with 60 features)"""
    try:
        predictions = []
        m = get_model()
        
        for idx, house in enumerate(houses):
            if len(house.features) != 60:
                raise HTTPException(status_code=400, detail=f"House {idx}: expected 60 features, got {len(house.features)}")
            
            input_features = np.array([house.features])
            predicted_price = m.predict(input_features)[0]
            
            predictions.append({
                "features_count": len(house.features),
                "predicted_price": round(predicted_price, 2)
            })
        
        return {
            "total": len(predictions),
            "predictions": predictions
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Run
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)