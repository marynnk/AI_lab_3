import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df_books = pd.read_csv('goodreads_books.csv')

print('Information', df_books.info())
print('\nDescription', df_books.describe())

df_books['rating'] = pd.to_numeric(df_books['rating'], errors='coerce')
df_books['pages'] = pd.to_numeric(df_books['pages'], errors='coerce')
df_books['numRatings'] = pd.to_numeric(df_books['numRatings'], errors='coerce')

#clean empty data for valuable columns
df_books = df_books.dropna(subset=['rating', 'pages', 'numRatings'])

plt.figure(figsize=(10, 6))
sns.histplot(df_books['rating'], bins=20, kde=True, color='teal')
plt.title('Mean dispersion of books ratings')
plt.xlabel('Mean Rate')
plt.ylabel('Frequency')

top_authors = df_books['author'].value_counts().head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_authors.values, y=top_authors.index, hue=top_authors.index, palette='coolwarm')
plt.title('Top 10 authors by books quantity Best Books')
plt.xlabel('Books quantity')

#Correlation between reviews, rating and mean rating, limit 1500 pages for better visualisation
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_books[df_books['pages'] < 2000], x='pages', y='rating', alpha=0.2)
plt.title('Dependency between pages quantity and rating')
plt.xlabel('Pages quantity')
plt.ylabel('Mean rate')


cols_for_corr = ['rating', 'pages', 'numRatings', 'bbeScore', 'bbeVotes']
existing_cols = [c for c in cols_for_corr if c in df_books.columns]

plt.figure(figsize=(10, 8))
sns.heatmap(df_books[existing_cols].corr(method='spearman'), annot=True, cmap='YlGnBu', fmt='.2f')
plt.title('Spearman Rank Correlation Matrix')


lang_dist = df_books['language'].value_counts().head(5)
plt.figure(figsize=(8, 8))
plt.pie(lang_dist, labels=lang_dist.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Top 5 languages')
plt.show()