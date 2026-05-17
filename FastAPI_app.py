# main.py (FastAPI version)
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np
import json
from typing import Optional, List
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import plotly.express as px
import uvicorn
import os

app = FastAPI(
    title="Marketing ROI Optimization API",
    description="API for analyzing and optimizing marketing campaign ROI",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Generate marketing data
def generate_marketing_data(n_campaigns: int = 100):
    np.random.seed(42)
    
    channels = ['Facebook Ads', 'Google Ads', 'Instagram', 'Email', 'LinkedIn', 'TikTok', 'YouTube']
    campaign_types = ['Brand Awareness', 'Lead Generation', 'Sales Promotion', 'Retargeting', 'Product Launch']
    
    data = []
    for i in range(n_campaigns):
        channel = np.random.choice(channels)
        campaign_type = np.random.choice(campaign_types)
        
        spend = np.random.uniform(1000, 50000)
        impressions = np.random.randint(10000, 1000000)
        
        channel_factors = {
            'Facebook Ads': {'ctr': 0.02, 'conv_rate': 0.03},
            'Google Ads': {'ctr': 0.035, 'conv_rate': 0.04},
            'Instagram': {'ctr': 0.015, 'conv_rate': 0.025},
            'Email': {'ctr': 0.08, 'conv_rate': 0.05},
            'LinkedIn': {'ctr': 0.025, 'conv_rate': 0.035},
            'TikTok': {'ctr': 0.01, 'conv_rate': 0.02},
            'YouTube': {'ctr': 0.012, 'conv_rate': 0.015}
        }
        
        ctr = channel_factors[channel]['ctr'] * np.random.uniform(0.7, 1.3)
        clicks = int(impressions * ctr)
        conv_rate = channel_factors[channel]['conv_rate'] * np.random.uniform(0.6, 1.4)
        conversions = int(clicks * conv_rate)
        revenue_per_conversion = np.random.uniform(50, 500)
        revenue = conversions * revenue_per_conversion
        profit = revenue - spend
        
        data.append({
            'campaign_id': f'CMP_{i+1:03d}',
            'channel': channel,
            'campaign_type': campaign_type,
            'spend': round(spend, 2),
            'impressions': impressions,
            'clicks': clicks,
            'conversions': conversions,
            'revenue': round(revenue, 2),
            'profit': round(profit, 2),
            'ctr': round(ctr, 4),
            'conversion_rate': round(conv_rate, 4),
            'cpa': round(spend/conversions, 2) if conversions > 0 else round(spend, 2),
            'roi': round((revenue - spend)/spend, 4) if spend > 0 else 0
        })
    
    return pd.DataFrame(data)

# Global DataFrame
df = generate_marketing_data(200)

class ROIOptimizer:
    def __init__(self, data):
        self.data = data
    
    def get_summary_stats(self):
        return {
            'total_campaigns': len(self.data),
            'total_spend': self.data['spend'].sum(),
            'total_revenue': self.data['revenue'].sum(),
            'total_profit': self.data['profit'].sum(),
            'overall_roi': (self.data['profit'].sum() / self.data['spend'].sum()) if self.data['spend'].sum() > 0 else 0,
            'avg_cpa': self.data['cpa'].mean(),
            'avg_roi': self.data['roi'].mean(),
            'channels': list(self.data['channel'].unique()),
            'campaign_types': list(self.data['campaign_type'].unique())
        }
    
    def get_channel_performance(self):
        channel_stats = self.data.groupby('channel').agg({
            'spend': 'sum',
            'revenue': 'sum',
            'profit': 'sum',
            'roi': 'mean',
            'cpa': 'mean',
            'ctr': 'mean',
            'conversion_rate': 'mean'
        }).round(3)
        
        channel_stats['efficiency_score'] = (
            channel_stats['roi'] * 0.4 +
            (1/channel_stats['cpa']) * 0.3 +
            channel_stats['conversion_rate'] * 0.3
        ).round(3)
        
        return channel_stats.sort_values('efficiency_score', ascending=False).reset_index().to_dict('records')
    
    def get_top_performers(self, n: int = 5):
        top = self.data.nlargest(n, 'roi')[['campaign_id', 'channel', 'roi', 'profit', 'spend']]
        return top.to_dict('records')
    
    def get_bottom_performers(self, n: int = 5):
        bottom = self.data.nsmallest(n, 'roi')[['campaign_id', 'channel', 'roi', 'profit', 'spend']]
        return bottom.to_dict('records')
    
    def get_budget_recommendations(self):
        channel_stats = self.data.groupby('channel')['spend'].sum()
        efficiency_scores = pd.Series(
            {item['channel']: item['efficiency_score'] 
             for item in self.get_channel_performance()}
        )
        
        # Recommend increasing budget for top 2 channels
        top_channels = efficiency_scores.nlargest(2).index.tolist()
        bottom_channels = efficiency_scores.nsmallest(2).index.tolist()
        
        recommendations = []
        for channel in top_channels:
            recommendations.append({
                'channel': channel,
                'action': 'increase',
                'percentage': 20,
                'reason': f'High efficiency score ({efficiency_scores[channel]:.2f})'
            })
        
        for channel in bottom_channels:
            recommendations.append({
                'channel': channel,
                'action': 'decrease',
                'percentage': 15,
                'reason': f'Low efficiency score ({efficiency_scores[channel]:.2f})'
            })
        
        return recommendations
    
    def predict_optimal_spend(self, features_input: dict):
        features = ['spend', 'ctr', 'conversion_rate', 'impressions']
        X = self.data[features]
        y = self.data['profit']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Prepare input
        input_data = [[
            features_input.get('spend', self.data['spend'].mean()),
            features_input.get('ctr', self.data['ctr'].mean()),
            features_input.get('conversion_rate', self.data['conversion_rate'].mean()),
            features_input.get('impressions', self.data['impressions'].mean())
        ]]
        
        predicted_profit = model.predict(input_data)[0]
        predicted_roi = (predicted_profit / features_input.get('spend', 1)) if features_input.get('spend', 1) > 0 else 0
        
        return {
            'predicted_profit': float(predicted_profit),
            'predicted_roi': float(predicted_roi),
            'features_used': features_input
        }

optimizer = ROIOptimizer(df)

# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def read_root():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Marketing ROI Optimization API</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 40px;
                border-radius: 10px;
                margin-bottom: 30px;
                text-align: center;
            }
            .endpoint {
                background: white;
                padding: 20px;
                margin: 15px 0;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            .method {
                display: inline-block;
                padding: 5px 10px;
                border-radius: 4px;
                font-weight: bold;
                color: white;
                margin-right: 10px;
            }
            .get { background-color: #10B981; }
            .post { background-color: #3B82F6; }
            .endpoint-url {
                font-family: monospace;
                background-color: #f8f9fa;
                padding: 10px;
                border-radius: 4px;
                margin: 10px 0;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>📊 Marketing ROI Optimization API</h1>
            <p>Analyze and optimize marketing campaign performance across multiple channels</p>
            <p><strong>Base URL:</strong> http://localhost:8000</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Summary Statistics</h3>
            <div class="endpoint-url">/api/summary</div>
            <p>Returns overall performance metrics and statistics.</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Channel Performance</h3>
            <div class="endpoint-url">/api/channels</div>
            <p>Returns detailed performance analysis for each marketing channel.</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Top Performers</h3>
            <div class="endpoint-url">/api/top-performers?n=5</div>
            <p>Returns the top N performing campaigns based on ROI.</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Bottom Performers</h3>
            <div class="endpoint-url">/api/bottom-performers?n=5</div>
            <p>Returns the bottom N performing campaigns based on ROI.</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Budget Recommendations</h3>
            <div class="endpoint-url">/api/recommendations</div>
            <p>Returns budget reallocation recommendations based on channel efficiency.</p>
        </div>
        
        <div class="endpoint">
            <span class="method post">POST</span>
            <h3>Predict Optimal Spend</h3>
            <div class="endpoint-url">/api/predict</div>
            <p>Predicts profit and ROI for given marketing parameters.</p>
            <p><strong>Request Body:</strong> {"spend": 10000, "ctr": 0.02, "conversion_rate": 0.03, "impressions": 100000}</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Get Raw Data</h3>
            <div class="endpoint-url">/api/data?limit=100</div>
            <p>Returns raw campaign data (CSV format).</p>
        </div>
        
        <div class="endpoint">
            <span class="method get">GET</span>
            <h3>Interactive Dashboard</h3>
            <div class="endpoint-url">/dashboard</div>
            <p>Access the interactive Streamlit dashboard.</p>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/api/summary")
async def get_summary():
    """Get summary statistics"""
    return optimizer.get_summary_stats()

@app.get("/api/channels")
async def get_channel_performance():
    """Get channel performance analysis"""
    return {"channels": optimizer.get_channel_performance()}

@app.get("/api/top-performers")
async def get_top_performers(n: int = Query(5, ge=1, le=20)):
    """Get top N performing campaigns"""
    return {"top_performers": optimizer.get_top_performers(n)}

@app.get("/api/bottom-performers")
async def get_bottom_performers(n: int = Query(5, ge=1, le=20)):
    """Get bottom N performing campaigns"""
    return {"bottom_performers": optimizer.get_bottom_performers(n)}

@app.get("/api/recommendations")
async def get_recommendations():
    """Get budget reallocation recommendations"""
    return {"recommendations": optimizer.get_budget_recommendations()}

@app.post("/api/predict")
async def predict_optimal_spend(features: dict):
    """Predict profit and ROI for given parameters"""
    try:
        result = optimizer.predict_optimal_spend(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/data")
async def get_raw_data(limit: int = Query(100, ge=1, le=1000)):
    """Get raw campaign data"""
    return df.head(limit).to_dict('records')

@app.get("/dashboard")
async def redirect_to_dashboard():
    """Redirect to Streamlit dashboard"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta http-equiv="refresh" content="0; url=http://localhost:8501">
        <title>Redirecting to Dashboard</title>
    </head>
    <body>
        <p>Redirecting to Streamlit Dashboard... <a href="http://localhost:8501">Click here if not redirected</a></p>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/api/visualization/roi-by-channel")
async def get_roi_by_chart():
    """Generate ROI by channel visualization"""
    channel_stats = df.groupby('channel')['roi'].mean().reset_index()
    
    fig = px.bar(
        channel_stats.sort_values('roi', ascending=True),
        x='roi',
        y='channel',
        orientation='h',
        title='Average ROI by Channel',
        color='roi',
        color_continuous_scale='RdYlGn'
    )
    fig.update_layout(height=400)
    
    return JSONResponse(content=fig.to_json())

@app.get("/api/visualization/spend-vs-roi")
async def get_spend_vs_roi():
    """Generate spend vs ROI scatter plot"""
    fig = px.scatter(
        df,
        x='spend',
        y='roi',
        color='channel',
        size='conversions',
        hover_data=['campaign_id', 'campaign_type', 'profit'],
        title='Spend vs ROI Analysis'
    )
    fig.update_layout(height=500)
    
    return JSONResponse(content=fig.to_json())

# Run both Streamlit and FastAPI
if __name__ == "__main__":
    import threading
    import subprocess
    
    def run_streamlit():
        subprocess.run(["streamlit", "run", "streamlit_app.py"])
    
    def run_fastapi():
        uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    
    # Start Streamlit in a separate thread
    streamlit_thread = threading.Thread(target=run_streamlit)
    streamlit_thread.start()
    
    # Run FastAPI
    run_fastapi()