from flask import Flask, request, render_template_string, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import random

# ------------------ Simulate Customer Data ------------------
np.random.seed(42)
data = pd.DataFrame({
    'customer_id': range(1, 21),
    'usage_frequency': np.random.randint(1, 20, 20),
    'last_login_days': np.random.randint(1, 60, 20),
    'support_tickets': np.random.randint(0, 5, 20),
    'recent_activity_score': np.random.randint(20, 100, 20),
    'churned': np.random.choice([0,1], 20, p=[0.8,0.2])
})

X = data[['usage_frequency','last_login_days','support_tickets','recent_activity_score']]
y = data['churned']
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X,y)

app = Flask(__name__)

# ------------------ HTML Template ------------------
html_template = """
<!DOCTYPE html>
<html>
<head>
<title>Proactive AI Dashboard</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
body { font-family:'Roboto', sans-serif; background:linear-gradient(120deg,#f0f2f5,#e6f0ff); }
h1 { text-align:center; margin:30px 0; color:#34495e; }
.card { border-radius:15px; box-shadow:0 10px 25px rgba(0,0,0,0.15); margin-bottom:20px; transition:transform 0.2s; }
.card:hover { transform:translateY(-5px); }
.bar-container { height:25px; border-radius:15px; background:#ddd; margin-top:10px; overflow:hidden; }
.bar { height:25px; border-radius:15px; text-align:right; color:white; padding-right:10px; line-height:25px; transition: width 0.5s; font-weight:bold; }
.badge { font-size:0.9rem; font-weight:bold; }
.btn-gradient { background:linear-gradient(to right,#FF416C,#FF4B2B); color:white; font-weight:bold; }
</style>
</head>
<body>
<div class="container">
<h1>🎯 Proactive AI - Customer Success Dashboard 🎯</h1>

<div class="row">
  <!-- Input Form -->
  <div class="col-md-4">
    <div class="card p-4">
      <h4>Predict Customer Churn</h4>
      <form action="/predict" method="post">
        <div class="mb-3"><label>Usage Frequency:</label><input type="number" name="usage_freq" class="form-control" required></div>
        <div class="mb-3"><label>Last Login (days):</label><input type="number" name="last_login" class="form-control" required></div>
        <div class="mb-3"><label>Support Tickets:</label><input type="number" name="tickets" class="form-control" required></div>
        <div class="mb-3"><label>Recent Activity Score:</label><input type="number" name="activity" class="form-control" required></div>
        <button type="submit" class="btn btn-gradient w-100">Predict & Suggest</button>
      </form>
      {% if prediction is defined %}
      <hr>
      <div><strong>Prediction:</strong> <span style="color:{{ color }}">{{ prediction }}</span></div>
      <div><strong>Churn Probability:</strong> {{ prob }}%</div>
      <div class="bar-container"><div class="bar" style="width:{{ prob }}%; background-color:{{ bar_color }}">{{ prob }}%</div></div>
      <div><strong>Suggested Outreach:</strong> {{ outreach }}</div>
      {% endif %}
    </div>
  </div>

  <!-- Top Customers and Chart -->
  <div class="col-md-8">
    <div class="row">
      {% for c in top_customers %}
      <div class="col-md-6">
        <div class="card p-3">
          <h5>Customer ID: {{ c.customer_id }} <span class="badge" style="background-color:{{ c.bar_color }}">{{ c.risk }}</span></h5>
          <p>Usage: {{ c.usage_frequency }}, Last Login: {{ c.last_login_days }} days</p>
          <p>Tickets: {{ c.support_tickets }}, Activity: {{ c.recent_activity_score }}</p>
          <div class="bar-container">
            <div class="bar" style="width:{{ c.prob }}%; background-color:{{ c.bar_color }}">{{ c.prob }}%</div>
          </div>
        </div>
      </div>
      {% endfor %}
    </div>

    <div class="card p-3 mt-3">
      <h4>Top 10 At-Risk Customers</h4>
      <canvas id="barChart"></canvas>
    </div>

    {% if trend_data is defined %}
    <div class="card p-3 mt-3">
      <h4>Input Customer Probability Trend vs Average</h4>
      <canvas id="lineChart"></canvas>
    </div>
    {% endif %}
  </div>
</div>
</div>

<script>
var ctx = document.getElementById('barChart').getContext('2d');
var chart = new Chart(ctx, {
    type:'bar',
    data:{
        labels:[{% for c in chart_customers %}"{{ c.customer_id }}",{% endfor %}],
        datasets:[{
            label:'Churn Probability %',
            data:[{% for c in chart_customers %}{{ c.prob }},{% endfor %}],
            backgroundColor:[{% for c in chart_customers %}"{{ c.bar_color }}",{% endfor %}]
        }]
    },
    options:{ responsive:true, plugins:{ legend:{ display:false } }, scales:{ y:{ beginAtZero:true, max:100 } } }
});

{% if trend_data is defined %}
var ctx2 = document.getElementById('lineChart').getContext('2d');
var lineChart = new Chart(ctx2, {
    type:'line',
    data:{
        labels: {{ trend_data.labels }},
        datasets:[
            { label:'Input Customer', data: {{ trend_data.input }}, borderColor:'#FF4B2B', tension:0.3, fill:false },
            { label:'Average Customers', data: {{ trend_data.avg }}, borderColor:'#2ecc71', tension:0.3, fill:false }
        ]
    },
    options:{ responsive:true, scales:{ y:{ beginAtZero:true, max:100 } } }
});
{% endif %}
</script>
</body>
</html>
"""

# ------------------ Helper ------------------
def risk_level(prob):
    if prob>70: return "High"
    elif prob>50: return "Medium"
    else: return "Low"

# ------------------ Routes ------------------
@app.route('/', methods=['GET'])
def home():
    probs = model.predict_proba(X)[:,1]*100
    df = X.copy()
    df['customer_id'] = data['customer_id']
    df['prob'] = probs.round(0).astype(int)
    top10 = df.sort_values(by='prob', ascending=False).head(10)
    top_customers=[]
    chart_customers=[]
    for _, row in top10.iterrows():
        color='#e74c3c' if row['prob']>70 else '#f39c12' if row['prob']>50 else '#2ecc71'
        top_customers.append({**row,'bar_color':color,'risk':risk_level(row['prob'])})
        chart_customers.append({**row,'bar_color':color})
    return render_template_string(html_template, top_customers=top_customers, chart_customers=chart_customers)

@app.route('/predict', methods=['POST'])
def predict():
    usage=float(request.form['usage_freq'])
    login=float(request.form['last_login'])
    tickets=float(request.form['tickets'])
    activity=float(request.form['activity'])
    features=[[usage,login,tickets,activity]]
    prob=model.predict_proba(features)[0][1]*100
    prediction="Will Churn" if prob>50 else "Active"
    color='#e74c3c' if prob>70 else '#f39c12' if prob>50 else '#2ecc71'
    bar_color=color
    outreach = "📞 Apology + Discount + Phone Call" if prob>70 and tickets>2 else \
               "✉️ Personalized Email + Tips" if prob>50 else \
               "👋 Friendly Check-in Email" if prob>30 else "✅ No Action Needed"

    probs_all=model.predict_proba(X)[:,1]*100
    df_all=X.copy()
    df_all['customer_id']=data['customer_id']
    df_all['prob']=probs_all.round(0).astype(int)
    top10=df_all.sort_values(by='prob', ascending=False).head(10)
    top_customers=[]
    chart_customers=[]
    for _, row in top10.iterrows():
        b='#e74c3c' if row['prob']>70 else '#f39c12' if row['prob']>50 else '#2ecc71'
        top_customers.append({**row,'bar_color':b,'risk':risk_level(row['prob'])})
        chart_customers.append({**row,'bar_color':b})

    trend_data={
        'labels': ["T-4","T-3","T-2","T-1","Current"],
        'input':[max(0,min(100,prob-10)), max(0,min(100,prob-5)), max(0,min(100,prob-2)), max(0,min(100,prob-1)), int(prob)],
        'avg':[int(np.mean(probs_all[:5])), int(np.mean(probs_all[1:6])), int(np.mean(probs_all[2:7])), int(np.mean(probs_all[3:8])), int(np.mean(probs_all[:5]))]
    }

    return render_template_string(html_template, prediction=prediction, prob=int(prob),
                                  bar_color=bar_color, color=color, outreach=outreach,
                                  top_customers=top_customers, chart_customers=chart_customers,
                                  trend_data=trend_data)

if __name__=='__main__':
    app.run(debug=True)