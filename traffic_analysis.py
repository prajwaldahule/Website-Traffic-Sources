# Website Traffic Sources Analysis
# internship project 3 - data analytics
# Prajwal Jitendra Dahule | CITS1288

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# load data
df = pd.read_csv('traffic_data.csv')
print("data loaded")
print("shape:", df.shape)
print(df.head())


# ------- data cleaning -------

df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%B')
df['Week'] = df['Date'].dt.isocalendar().week

print("\nnull values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
print("records after cleaning:", len(df))


# ------- analysis -------

total_sessions = df['Sessions'].sum()
total_users = df['Users'].sum()
total_conversions = df['Conversions'].sum()
avg_bounce = df['Bounce_Rate'].mean()

print(f"\ntotal sessions: {total_sessions}")
print(f"total users: {total_users}")
print(f"total conversions: {total_conversions}")
print(f"average bounce rate: {avg_bounce:.2f}%")

# source wise totals
source_sessions = df.groupby('Source')['Sessions'].sum().sort_values(ascending=False)
source_conversions = df.groupby('Source')['Conversions'].sum().sort_values(ascending=False)
source_bounce = df.groupby('Source')['Bounce_Rate'].mean().sort_values()

# monthly totals
monthly_sessions = df.groupby(['Month', 'Month_Name'])['Sessions'].sum().reset_index()
monthly_sessions = monthly_sessions.sort_values('Month')
monthly_users = df.groupby('Month')['Users'].sum()

print("\nsource wise sessions:")
print(source_sessions)

print("\nsource wise conversions:")
print(source_conversions)

print("\nbounce rate by source (lower is better):")
print(source_bounce)


# ------- visualizations -------

fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle('Website Traffic Sources Analysis - 2024', fontsize=18, fontweight='bold')

month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
colors = ['#4472C4', '#ED7D31', '#A9D18E', '#FF6B6B', '#9C27B0']
sources = ['Google', 'Facebook', 'Direct', 'Email', 'Instagram']
source_colors = dict(zip(sources, colors))

# chart 1 - monthly sessions trend by source
ax1 = axes[0, 0]
for source in sources:
    src_data = df[df['Source'] == source].groupby('Month')['Sessions'].sum()
    ax1.plot(month_labels[:len(src_data)], src_data.values,
             marker='o', label=source, linewidth=2,
             color=source_colors[source])
ax1.set_title('Monthly Sessions by Traffic Source')
ax1.set_ylabel('Total Sessions')
ax1.legend(fontsize=8)
ax1.grid(True, linestyle='--', alpha=0.4)

# chart 2 - source wise total sessions bar
ax2 = axes[0, 1]
bar_colors = [source_colors[s] for s in source_sessions.index]
bars = ax2.bar(source_sessions.index, source_sessions.values, color=bar_colors)
ax2.set_title('Total Sessions by Source')
ax2.set_ylabel('Sessions')
for bar, val in zip(bars, source_sessions.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
             str(val), ha='center', fontsize=9, fontweight='bold')
ax2.grid(True, axis='y', linestyle='--', alpha=0.4)

# chart 3 - traffic source pie chart
ax3 = axes[1, 0]
ax3.pie(source_sessions.values, labels=source_sessions.index,
        autopct='%1.1f%%', colors=[source_colors[s] for s in source_sessions.index],
        startangle=90, wedgeprops={'edgecolor': 'white'})
ax3.set_title('Traffic Source Distribution')

# chart 4 - bounce rate comparison
ax4 = axes[1, 1]
bounce_colors = ['#A9D18E' if b < 45 else '#ED7D31' if b < 55 else '#FF6B6B'
                 for b in source_bounce.values]
bars2 = ax4.bar(source_bounce.index, source_bounce.values, color=bounce_colors)
ax4.set_title('Average Bounce Rate by Source')
ax4.set_ylabel('Bounce Rate (%)')
ax4.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% mark')
for bar, val in zip(bars2, source_bounce.values):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=9)
ax4.legend()
ax4.grid(True, axis='y', linestyle='--', alpha=0.4)

# chart 5 - conversions by source
ax5 = axes[2, 0]
conv_colors = [source_colors[s] for s in source_conversions.index]
bars3 = ax5.bar(source_conversions.index, source_conversions.values, color=conv_colors)
ax5.set_title('Total Conversions by Source')
ax5.set_ylabel('Conversions')
for bar, val in zip(bars3, source_conversions.values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             str(val), ha='center', fontsize=9, fontweight='bold')
ax5.grid(True, axis='y', linestyle='--', alpha=0.4)

# chart 6 - sessions vs users monthly
ax6 = axes[2, 1]
x = range(len(month_labels))
width = 0.35
ax6.bar([i - width/2 for i in x], monthly_sessions['Sessions'].values,
        width=width, label='Sessions', color='#4472C4', alpha=0.8)
ax6.bar([i + width/2 for i in x], monthly_users.values,
        width=width, label='Users', color='#ED7D31', alpha=0.8)
ax6.set_title('Monthly Sessions vs Users')
ax6.set_ylabel('Count')
ax6.set_xticks(list(x))
ax6.set_xticklabels(month_labels)
ax6.legend()
ax6.grid(True, axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('traffic_visualizations.png', dpi=150, bbox_inches='tight')
plt.show()
print("charts saved")


# ------- prediction model -------

# predicting next month total sessions
monthly_total = df.groupby('Month')['Sessions'].sum().reset_index()
X = monthly_total['Month'].values.reshape(-1, 1)
y = monthly_total['Sessions'].values

model = LinearRegression()
model.fit(X, y)

july_pred = model.predict([[7]])[0]
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print(f"\nprediction results:")
print(f"R2 score: {r2:.4f}")
print(f"MAE: {mae:.0f}")
print(f"predicted sessions for July 2024: {july_pred:.0f}")

# prediction chart
fig2, ax = plt.subplots(figsize=(9, 5))
ax.scatter(X, y, color='#4472C4', s=80, zorder=5, label='Actual Sessions')
ax.plot(X, y_pred, color='#ED7D31', linewidth=2, label='Regression Line')
ax.scatter([7], [july_pred], color='green', s=150, zorder=6, marker='*',
           label=f'July Prediction: {july_pred:.0f}')
ax.set_title('Website Traffic Prediction - July 2024')
ax.set_xlabel('Month')
ax.set_ylabel('Total Sessions')
ax.set_xticks(range(1, 8))
ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul(pred)'])
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('traffic_prediction.png', dpi=150, bbox_inches='tight')
plt.show()
print("prediction chart saved")


# summary
print("\n--- Final Summary ---")
print(f"total records: {len(df)}")
print(f"total sessions: {total_sessions}")
print(f"total users: {total_users}")
print(f"total conversions: {total_conversions}")
print(f"top traffic source: {source_sessions.idxmax()}")
print(f"best conversion source: {source_conversions.idxmax()}")
print(f"lowest bounce rate: {source_bounce.idxmin()} ({source_bounce.min():.1f}%)")
print(f"july prediction: {july_pred:.0f} sessions")
