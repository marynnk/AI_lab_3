import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_context(
    "notebook",
    font_scale=1.5,
    rc={
        "figure.figsize": (12, 9),
        "axes.titlesize": 18
    }
)

df = pd.read_csv("./cardio_train.csv", sep=";", index_col="id")

for c in df.columns:
    n = df[c].nunique()
    print(c)
    if n <= 3:
        print(n, sorted(df[c].value_counts().to_dict().items()))
    else:
        print(n)
    print(10 * '-')

print("\nCorrelation", df.corr())

df_uniques = pd.melt(frame=df, value_vars=['gender', 'cholesterol','gluc', 'smoke', 'alco','active', 'cardio'])
df_uniques = pd.DataFrame(df_uniques.groupby(['variable', 'value'])['value'].count()).sort_index(level=[0, 1]).rename(columns={'value': 'count'}) .reset_index()
sns.catplot(x='variable', y='count', hue='value', data=df_uniques, kind = 'bar', aspect = 3)


df_uniques = pd.melt(frame=df, value_vars=['gender','cholesterol','gluc','smoke', 'alco', 'active'],id_vars=['cardio'])
df_uniques = (pd.DataFrame(df_uniques.groupby(['variable', 'value', 'cardio'])['value'].count())
              .sort_index(level=[0, 1])
              .rename(columns={'value': 'count'})
              .reset_index())
sns.catplot(x='variable', y='count', hue='value', col='cardio', data=df_uniques, kind='bar')

print("\nMean height by gender:")
print(df.groupby('gender')['height'].mean())

print("\nMean weight by gender:")
print(df.groupby('gender')['weight'].mean())

longformat = pd.melt(frame=df, value_vars='height', id_vars='gender')
plt.figure(figsize=(10, 6))
sns.violinplot(data=longformat, x='variable', y='value', hue='gender', density_norm='count')
plt.title('Height by gender (Violin Plot)')

plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['gender'] == 1]['height'], label='Gender 1', fill=True)
sns.kdeplot(df[df['gender'] == 2]['height'], label='Gender 2', fill=True)
plt.title('Height (KDE Plot)')
plt.legend()

plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['gender'] == 1]['weight'], label='Gender 1', fill=True)
sns.kdeplot(df[df['gender'] == 2]['weight'], label='Gender 2', fill=True)
plt.title('Weight (KDE Plot)')
plt.legend()

corr_matrix = df.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.1f', cmap='coolwarm', square=True, linewidths=0.5)
plt.title('Correlation Matrix of Features')

plt.figure(figsize=(12, 10))
spearman_corr = df.corr(method='spearman')
sns.heatmap(spearman_corr, annot=True, fmt='.2f', cmap='viridis', square=True)
plt.title('Spearman Rank Correlation Matrix')

print("\nTop Spearman Correlations:")
corr_unstacked = spearman_corr.unstack().sort_values(ascending=False)
print(corr_unstacked[corr_unstacked < 1].head(10))


df['age_years'] = (df['age'] // 365.25).astype(int)

plt.figure(figsize=(15, 8))
sns.countplot(x='age_years', hue='cardio', data=df)

plt.title('Sick vs helsi people by age')
plt.xlabel('Age (years)')
plt.ylabel('Quantity')
plt.legend(title='Result', labels=['Healthy (0)', 'Sick (1)'])
plt.xticks(rotation=45)
plt.show()

age_cardio_dist = pd.crosstab(df['age_years'], df['cardio'])
first_age = age_cardio_dist[age_cardio_dist[1] > age_cardio_dist[0]].index.min()
print(f"\nPeople with cardio diseases become greater then healthy people at age: {first_age} years")