import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import ttest_ind

# ---------------------------------------------------------
# 1. EDA ANALYSIS
# Objective: To understand the data structure, clean the dataset, 
# and identify the primary hotspots for cyber incidents.
# ---------------------------------------------------------
df = pd.read_csv("final_kaggle_cyber_dataset.csv")
df['last_reported_at'] = pd.to_datetime(df['last_reported_at'])
df = df.dropna().drop_duplicates()

print("--- EDA: Top 10 Countries ---")
top_countries = df['country_name'].value_counts().head(10)
print(top_countries)
print("\n--- Basic Statistics ---")
print(df.describe())

# ---------------------------------------------------------
# 2. CORRELATION
# Objective: To examine the linear relationship between numeric 
# features like abuse confidence score and severity.
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
correlation_matrix = df[numeric_cols].corr()

sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap of Numeric Variables")
plt.savefig("correlation_heatmap.png")
print("\n--- Correlation Matrix ---")
print(correlation_matrix)

# ---------------------------------------------------------
# 3. VISUALIZATION (4 Types of Graphs)
# Objective: To visually represent geographical, categorical, 
# and temporal distributions of cyber threats.
# ---------------------------------------------------------

# Graph 1: Bar Chart (Categorical Comparison)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_countries.values, y=top_countries.index, palette='viridis')
plt.title('Top 10 Countries by Incident Count')
plt.xlabel('Number of Incidents')

# Graph 2: Pie Chart (Proportional Distribution)
plt.figure(figsize=(8, 8))
df['continent'].value_counts().plot.pie(autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Incidents Distribution by Continent')
plt.ylabel('')


# Graph 3: Line Plot (Time-Series Trends)
plt.figure(figsize=(12, 6))
time_trend = df.set_index('last_reported_at').resample('10S').size()
plt.plot(time_trend.index, time_trend.values, color='red', linewidth=1)
plt.title('Attack Frequency over Time (10-Second Intervals)')
plt.ylabel('Incident Count')
plt.grid(True, alpha=0.3)


# Graph 4: Box Plot (Distribution/Outlier Analysis)
df_agg = df.groupby(['country_name', 'continent', 'reported_hour']).size().reset_index(name='count')
plt.figure(figsize=(12, 6))
sns.boxplot(x='continent', y='count', data=df_agg)
plt.title("Regional Spread of Incident Counts per Country")
plt.xticks(rotation=45)

# ---------------------------------------------------------
# 4. HYPOTHESIS
# Objective: To statistically verify if the difference in attack 
# volumes between North America and Europe is significant.
# ---------------------------------------------------------
na_counts = df_agg[df_agg['continent'] == 'North America']['count']
eu_counts = df_agg[df_agg['continent'] == 'Europe']['count']

print("\n--- Hypothesis Testing (T-test) ---")
if len(na_counts) > 1 and len(eu_counts) > 1:
    t_stat, p_val = ttest_ind(na_counts, eu_counts)
    print(f"Null Hypothesis: Average attacks in NA and Europe are the same.")
    print(f"P-value: {p_val:.4f}")
    if p_val < 0.05:
        print("Conclusion: Reject Null Hypothesis (The difference is statistically significant).")
    else:
        print("Conclusion: Fail to Reject Null Hypothesis (No significant difference found).")

# ---------------------------------------------------------
# 5. SINGLE LINEAR REGRESSION
# Objective: To model and predict the frequency of attacks over 
# time (seconds) and evaluate the model using $MSE$ and $R^2$.
# ---------------------------------------------------------
# Preparing data: Count incidents per second
reg_data = df.set_index('last_reported_at').resample('1S').size().reset_index(name='incidents')
reg_data['time_index'] = range(len(reg_data))

X = reg_data[['time_index']].values
y = reg_data['incidents'].values

model = LinearRegression().fit(X, y)
y_pred = model.predict(X)

mse_val = mean_squared_error(y, y_pred)
r2_val = r2_score(y, y_pred)

print("\n--- Single Linear Regression Results ---")
print(f"Mean Squared Error (MSE): {mse_val:.4f}")
print(f"R-squared Score (R2): {r2_val:.4f}")
print(f"Regression Formula: $y = {model.coef_[0]:.4f}x + {model.intercept_:.4f}$")

plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', alpha=0.3, label='Actual Data')
plt.plot(X, y_pred, color='red', label='Regression Line')
plt.title('Linear Regression: Attack Frequency Prediction')
plt.xlabel('Time (Seconds from start)')
plt.ylabel('Incidents per Second')
plt.legend()

plt.show()
