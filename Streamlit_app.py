import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Marketing ROI Optimizer", page_icon="📈", layout="wide")

# -------------------- DARK THEME --------------------
st.markdown("""
<style>
.stApp {background-color:#0F172A;color:#E2E8F0}
.metric-card {background:#1E293B;padding:15px;border-radius:10px;margin-bottom:10px}
.insight-box {background:#0B3B2E;padding:12px;border-radius:8px;margin:8px 0}
.warning-box {background:#3F2A00;padding:12px;border-radius:8px;margin:8px 0}
</style>
""", unsafe_allow_html=True)

st.title("📊 AI Marketing ROI Optimization System")

# -------------------- DATA GENERATOR --------------------
@st.cache_data
def generate_data(n=200):
    np.random.seed(42)
    channels = ['Google Ads','Facebook Ads','Instagram','Email','LinkedIn','TikTok','YouTube']
    data=[]
    for i in range(n):
        spend=np.random.uniform(1000,50000)
        impressions=np.random.randint(20000,800000)
        ctr=np.random.uniform(0.01,0.08)
        clicks=impressions*ctr
        conv=np.random.uniform(0.01,0.06)
        conversions=clicks*conv
        revenue=conversions*np.random.uniform(40,400)
        profit=revenue-spend
        data.append([f"CMP_{i+1:03d}",np.random.choice(channels),"Sales",spend,impressions,clicks,conversions,revenue,profit])
    df=pd.DataFrame(data,columns=['Campaign_ID','Channel','Campaign_Type','Spend','Impressions','Clicks','Conversions','Revenue','Profit'])
    df['ROI']=df['Profit']/df['Spend']
    df['CPA']=df['Spend']/df['Conversions'].replace(0,np.nan)
    return df

# -------------------- FILE UPLOAD --------------------
st.sidebar.header("📂 Upload Data")
file=st.sidebar.file_uploader("Upload CSV or Excel",type=["csv","xlsx"])

if file:
    df=pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
else:
    df=generate_data()

# Auto calculations
df['Profit']=df.get('Profit',df['Revenue']-df['Spend'])
df['ROI']=df.get('ROI',df['Profit']/df['Spend'])
df['CPA']=df.get('CPA',df['Spend']/df['Conversions'].replace(0,np.nan))

# -------------------- KPIs --------------------
st.subheader("📊 Performance Overview")
c1,c2,c3,c4=st.columns(4)
c1.metric("Total Spend",f"${df['Spend'].sum():,.0f}")
c2.metric("Total Revenue",f"${df['Revenue'].sum():,.0f}")
c3.metric("Overall ROI",f"{(df['Profit'].sum()/df['Spend'].sum()):.1%}")
c4.metric("Avg CPA",f"${df['CPA'].mean():.0f}")

# -------------------- SMART ALERTS --------------------
st.subheader("⚠ Smart Alerts")
if df['ROI'].mean()<0.2:
    st.warning("Overall ROI is low. Budget optimization recommended.")
if df['CPA'].mean()>df['CPA'].median()*1.5:
    st.warning("CPA is higher than normal.")

# -------------------- TOP & BOTTOM --------------------
col1,col2=st.columns(2)
with col1:
    st.subheader("🏆 Top Campaigns")
    for _,r in df.nlargest(3,'ROI').iterrows():
        st.markdown(f"<div class='insight-box'><b>{r.Campaign_ID}</b> ROI: {r.ROI:.1%} Profit: ${r.Profit:,.0f}</div>",unsafe_allow_html=True)

with col2:
    st.subheader("📉 Weak Campaigns")
    for _,r in df.nsmallest(3,'ROI').iterrows():
        loss=-r.Profit if r.Profit<0 else 0
        st.markdown(f"<div class='warning-box'><b>{r.Campaign_ID}</b> ROI: {r.ROI:.1%} Loss: ${loss:,.0f}</div>",unsafe_allow_html=True)

# -------------------- BUDGET SIMULATOR --------------------
st.subheader("🎛 Budget Reallocation Simulator")
shift=st.slider("Shift % budget from worst to best campaigns",0,50,10)
top=df.nlargest(3,'ROI')
bottom=df.nsmallest(3,'ROI')
reallocated=bottom['Spend'].sum()*shift/100
expected_gain=reallocated*(top['ROI'].mean()-bottom['ROI'].mean())
st.info(f"Estimated Profit Increase: ${expected_gain:,.0f}")

# -------------------- ROI PREDICTION --------------------
st.subheader("🤖 ROI Prediction Tool")
with st.form("predict"):
    ch=st.selectbox("Channel",df['Channel'].unique())
    spend=st.number_input("Budget",1000,100000,5000)
    ctr=st.slider("Expected CTR",0.01,0.1,0.03)
    conv=st.slider("Expected Conversion Rate",0.01,0.1,0.04)
    submit=st.form_submit_button("Predict")

if submit:
    X=df[['Spend','Impressions','Clicks','Conversions']]
    y=df['Profit']
    model=RandomForestRegressor().fit(X,y)
    pred_profit=model.predict([[spend,spend/ctr,spend,spend*conv]])[0]
    st.success(f"Predicted Profit: ${pred_profit:,.0f} | ROI: {pred_profit/spend:.1%}")

# -------------------- CHANNEL SCORECARD --------------------
st.subheader("🏆 Channel Scorecard")
score=df.groupby('Channel')['ROI'].mean().sort_values(ascending=False)
st.dataframe(score.to_frame("Avg ROI"))

# -------------------- STRATEGY QUADRANT --------------------
st.subheader("📌 Campaign Strategy Matrix")
fig=px.scatter(df,x='Spend',y='ROI',color='Channel',hover_data=['Campaign_ID'])
st.plotly_chart(fig,use_container_width=True)

# -------------------- AI INSIGHTS --------------------
st.subheader("💡 AI Insights")
best=score.idxmax()
worst=score.idxmin()
st.write(f"Channel **{best}** is performing best. Consider increasing its budget.")
st.write(f"Channel **{worst}** shows lowest ROI. Optimization recommended.")

# -------------------- TIME TRENDS --------------------
if 'Date' in df.columns:
    st.subheader("📅 Trend Analysis")
    df['Date']=pd.to_datetime(df['Date'])
    trend=df.groupby('Date')['ROI'].mean().reset_index()
    fig=px.line(trend,x='Date',y='ROI')
    st.plotly_chart(fig,use_container_width=True)
