import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

# --- Page Configuration ---
# Set the layout to wide mode for a dashboard feel
st.set_page_config(
    page_title="Keyword Opportunity Dashboard",
    page_icon="🚀",
    layout="wide"
)

# --- Caching Functions for Optimal Performance ---
@st.cache_data
def load_data():
    """
    Loads the processed data. It's cached so this only runs once per session
    or when the file changes.
    """
    df = pd.read_csv('data/processed_data.csv')
    df['datetime'] = pd.to_datetime(df['datetime'])
    return df

@st.cache_resource
def load_models():
    """
    Loads the ML models. Caching this as a resource prevents reloading the model
    on every interaction.
    """
    with open('models/tfidf_vectorizer.pkl', 'rb') as f_vec:
        vectorizer = pickle.load(f_vec)
    with open('models/kmeans_model.pkl', 'rb') as f_model:
        kmeans_model = pickle.load(f_model)
    return vectorizer, kmeans_model

# --- Helper Function for Business Logic ---
def calculate_opportunity_score(df):
    """
    Calculates a 'Keyword Opportunity Score' to find "golden keywords".
    Score is higher for keywords with high demand (ppc), high engagement (ctr),
    and low competition.
    """
    # Normalize columns to a 0-1 scale for fair scoring
    df['norm_ppc'] = (df['ppc'] - df['ppc'].min()) / (df['ppc'].max() - df['ppc'].min())
    df['norm_ctr'] = (df['ctr_estimate'] - df['ctr_estimate'].min()) / (df['ctr_estimate'].max() - df['ctr_estimate'].min())
    # Invert competition so low competition gets a high score
    df['norm_comp'] = 1 - ((df['competition'] - df['competition'].min()) / (df['competition'].max() - df['competition'].min()))

    # Calculate score with higher weight on demand and engagement
    df['opportunity_score'] = (df['norm_ppc'] * 0.4) + (df['norm_ctr'] * 0.4) + (df['norm_comp'] * 0.2)
    return df

# --- Load Data and Models at the Start ---
try:
    df = load_data()
    vectorizer, kmeans_model = load_models()
except FileNotFoundError:
    st.error("ERROR: Model or data files not found. Please run the data processing and model training notebooks first.")
    st.stop()


# --- UI: Sidebar Filters ---
st.sidebar.header("Dashboard Filters ⚙️")

# City Filter
selected_city = st.sidebar.selectbox("Select a City:", sorted(df['location'].unique()))

# Filter by city to get available sub-filters
city_df = df[df['location'] == selected_city].copy()

# Dynamic Category Filter
available_categories = sorted(city_df['category'].unique())
selected_category = st.sidebar.selectbox("Select a Category:", ["All"] + available_categories)

# Dynamic Intent Filter
available_intents = sorted(city_df['intent'].unique())
selected_intent = st.sidebar.selectbox("Select User Intent:", ["All"] + available_intents)

# Device Filter
selected_device = st.sidebar.selectbox("Select Device:", ["All", "Mobile", "Desktop"])

# Top N slider
top_n = st.sidebar.slider("Number of Keywords to Display:", min_value=5, max_value=50, value=10)


# --- Apply Filters to the Data ---
filtered_df = city_df.copy()
if selected_category != "All":
    filtered_df = filtered_df[filtered_df['category'] == selected_category]
if selected_intent != "All":
    filtered_df = filtered_df[filtered_df['intent'] == selected_intent]
if selected_device != "All":
    filtered_df = filtered_df[filtered_df['device'] == selected_device]

# --- Main Dashboard ---
st.title(f"📈 Keyword Intelligence Dashboard: {selected_city}")
st.markdown("An interactive tool to analyze search trends, identify market opportunities, and get AI-powered keyword recommendations.")

if filtered_df.empty:
    st.warning("No data available for the selected filters. Please try a different combination.")
else:
    # --- Section 1: Business Intelligence Overview ---
    st.header("Business Intelligence Overview")

    # The Keyword Opportunity Matrix
    st.markdown("#### 💎 Keyword Opportunity Matrix")
    st.markdown("Find your 'golden keywords' in the top-left quadrant: high demand, low competition.")

    fig_matrix = px.scatter(
        filtered_df,
        x="competition",
        y="ppc",
        size="ctr_estimate",
        color="category",
        hover_name="keyword",
        title="Demand vs. Competition",
        labels={"competition_ctr": "Market Competition →", "ppc": "Search Demand (PPC) →"},
        size_max=60
    )
    fig_matrix.update_layout(xaxis_title="Market Competition → (More Saturated)", yaxis_title="Search Demand (PPC) → (More Popular)")
    st.plotly_chart(fig_matrix, use_container_width=True)


    # --- Section 2: Top Keywords & Trend Analysis ---
    st.header("Top Keywords & Trend Analysis")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"#### 🏆 Top {top_n} Opportunity Keywords")
        scored_df = calculate_opportunity_score(filtered_df.copy())
        top_keywords = scored_df.sort_values('opportunity_score', ascending=False).head(top_n)
        st.dataframe(top_keywords[['keyword', 'ppc', 'competition', 'ctr_estimate', 'opportunity_score']],
                     column_config={"opportunity_score": st.column_config.ProgressColumn("Opportunity", format="%.2f", min_value=0, max_value=1)})

    with col2:
        st.markdown("#### ⏳ Search Demand Over Time")
        time_series = filtered_df.set_index('datetime').resample('M')['ppc'].sum()
        fig_trend = px.line(time_series, x=time_series.index, y='ppc', title="Monthly Search Popularity (PPC)")
        st.plotly_chart(fig_trend, use_container_width=True)


    # --- Section 3: AI-Powered Recommendation Engine ---
    st.header("🤖 AI-Powered Recommendation Engine")
    st.markdown("Select a keyword to get two types of recommendations: thematically similar terms (Content-Based) and keywords searched by the same users (Collaborative Filtering).")

    # Use the filtered list of keywords for the selectbox
    available_keywords = sorted(filtered_df['keyword'].unique())
    if available_keywords:
        user_keyword = st.selectbox("Select a keyword to analyze:", available_keywords)

        if user_keyword:
            rec_col1, rec_col2 = st.columns(2)

            # Recommendation Type 1: Content-Based (from K-Means)
            with rec_col1:
                st.markdown("#### 📝 Thematically Related Keywords")
                try:
                    keyword_cluster = filtered_df[filtered_df['keyword'] == user_keyword]['cluster'].iloc[0]
                    related_keywords = filtered_df[
                        (filtered_df['cluster'] == keyword_cluster) &
                        (filtered_df['keyword'] != user_keyword)
                    ]['keyword'].unique()

                    if len(related_keywords) > 0:
                        for kw in list(related_keywords)[:10]:
                            st.info(f"- {kw}")
                    else:
                        st.warning("No other unique keywords found in this topic cluster.")
                except IndexError:
                    st.error("Could not find this keyword in the ML model.")

            # Recommendation Type 2: Collaborative Filtering (User-based)
            with rec_col2:
                st.markdown("#### 🤝 Users Also Searched For...")
                try:
                    # Find users who searched for the selected keyword
                    target_users = df[df['keyword'] == user_keyword]['user_id'].unique()

                    # Find all other keywords those users searched for
                    collaborative_keywords = df[
                        (df['user_id'].isin(target_users)) &
                        (df['keyword'] != user_keyword)
                    ]
                    # Get the top 10 most frequent keywords from that list
                    top_collaborative = collaborative_keywords['keyword'].value_counts().nlargest(10).index.tolist()

                    if top_collaborative:
                        for kw in top_collaborative:
                            st.success(f"- {kw}")
                    else:
                        st.warning("No other search patterns found from this user group.")
                except Exception as e:
                    st.error(f"Could not generate collaborative recommendations. Error: {e}")
