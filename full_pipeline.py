import pandas as pd
import pickle
import re
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import os

# --- 0. Project Setup and Configuration ---
print("--- Starting the Keyword Analysis Pipeline ---")

# Define file paths
# Ensure the required directories exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

RAW_DATA_PATH = 'data/100k.csv'
PROCESSED_DATA_PATH = 'data/processed_data.csv'
VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'
MODEL_PATH = 'models/kmeans_model.pkl'

# --- 1. Data Cleaning and Preparation ---
print("\n[Step 1/3] Starting Data Cleaning and Preparation...")

try:
    df_raw = pd.read_csv(RAW_DATA_PATH)
    print(f"Successfully loaded raw data. Shape: {df_raw.shape}")
except FileNotFoundError:
    print(f"ERROR: Raw data file not found at '{RAW_DATA_PATH}'. Please add your data file to proceed.")
    exit()

# Create a working copy
df_cleaned = df_raw.copy()

# Keep 'user_id_hash' for collaborative filtering, drop other irrelevant columns
columns_to_drop = ['random_code', 'dummy_text', 'na_field', 'misc_number', 'irrelevant_flag']
df_cleaned = df_cleaned.drop(columns=columns_to_drop)

# --- Advanced Text Normalization ---
df_cleaned['keyword'] = df_cleaned['keyword'].str.lower()
df_cleaned['location'] = df_cleaned['location'].str.lower()
df_cleaned['keyword'] = df_cleaned['keyword'].str.replace(r'[^a-z0-9\s]', '', regex=True)

cities = df_cleaned['location'].unique().tolist()
city_pattern = r'\b(' + '|'.join(cities) + r')\b'
df_cleaned['keyword'] = df_cleaned['keyword'].str.replace(city_pattern, '', regex=True)

df_cleaned['keyword'] = df_cleaned['keyword'].str.replace(r'\s+(in|at|near|from|for)\s+', ' ', regex=True)
df_cleaned['keyword'] = df_cleaned['keyword'].str.strip()

# --- Feature Engineering & Final Cleanup ---
df_cleaned['datetime'] = pd.to_datetime(df_cleaned['datetime'])
df_cleaned.dropna(inplace=True)
df_cleaned = df_cleaned[df_cleaned['keyword'] != '']

df_cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
print(f"Data cleaning complete. Processed file saved to '{PROCESSED_DATA_PATH}'")


# --- 2. Exploratory Data Analysis (EDA) ---
print("\n[Step 2/3] Starting Exploratory Data Analysis...")
df_eda = pd.read_csv(PROCESSED_DATA_PATH)
df_eda['datetime'] = pd.to_datetime(df_eda['datetime'])

# EDA 1: Time-Series Analysis
print("Generating EDA Plot 1: Overall Monthly Search Demand...")
time_series_df = df_eda.set_index('datetime').resample('M')['ppc'].sum().reset_index()
fig1 = px.line(time_series_df, x='datetime', y='ppc', title='Overall Monthly Search Demand (by PPC)')
# In a script, fig.show() will open a browser window for each plot.
# fig1.show() # Uncomment this line if you want to see the interactive plot

# EDA 2: Keyword Opportunity Matrix
print("Generating EDA Plot 2: Keyword Opportunity Matrix...")
fig2 = px.scatter(
    df_eda.sample(min(5000, len(df_eda))), # Use a sample for performance
    x="competition", y="ppc", size="ctr_estimate", color="category",
    hover_name="keyword", title="Keyword Opportunity Matrix (Demand vs. Competition)"
)
# fig2.show() # Uncomment this line if you want to see the interactive plot
print("EDA complete. Plots can be viewed by uncommenting the 'fig.show()' lines.")


# --- 3. ML Model Training ---
print("\n[Step 3/3] Starting ML Model Training...")
df_model = pd.read_csv(PROCESSED_DATA_PATH)

# Text Vectorization with TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', min_df=3)
tfidf_matrix = vectorizer.fit_transform(df_model['keyword'])
print(f"TF-IDF matrix created with shape: {tfidf_matrix.shape}")

# K-Means Clustering
# NOTE: The optimal 'k' should be found using the Elbow Method from the notebook.
# We are hardcoding it here for this automated script.
OPTIMAL_K = 30
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init='auto')

# Fit model and add cluster labels to the dataframe
df_model['cluster'] = kmeans.fit_predict(tfidf_matrix)
print(f"K-Means model trained with k={OPTIMAL_K}.")

# --- Save All Artifacts ---
# Save the vectorizer
with open(VECTORIZER_PATH, 'wb') as f:
    pickle.dump(vectorizer, f)

# Save the trained model
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(kmeans, f)

# Save the final dataframe with cluster labels, overwriting the processed data file
df_model.to_csv(PROCESSED_DATA_PATH, index=False)

print("\n--- Pipeline Finished Successfully! ---")
print(f"1. Final data with cluster labels saved to '{PROCESSED_DATA_PATH}'")
print(f"2. TF-IDF vectorizer saved to '{VECTORIZER_PATH}'")
print(f"3. K-Means model saved to '{MODEL_PATH}'")
print("\nYou are now ready to run the Streamlit app.")

