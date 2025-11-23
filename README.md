# I.K.R.S - Keyword Intelligence Dashboard

A Streamlit-based web application for analyzing keyword search trends, identifying market opportunities, and generating AI-powered keyword recommendations.

## Features

- **Interactive Dashboard**: Filter keywords by city, category, intent, and device
- **Keyword Opportunity Matrix**: Visualize demand vs. competition
- **Trend Analysis**: Monthly search popularity over time
- **AI Recommendations**: Content-based and collaborative filtering suggestions
- **Business Intelligence**: Opportunity scoring for golden keywords

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/I.K.R.S.git
   cd I.K.R.S
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the data processing pipeline:
   ```bash
   python full_pipeline.py
   ```

4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Project Structure

- `app.py` - Main Streamlit application
- `full_pipeline.py` - Data cleaning, EDA, and model training
- `data/` - Raw and processed datasets
- `models/` - Trained ML models
- `notebooks/` - Jupyter notebooks for exploration

## Requirements

- Python 3.8+
- pandas
- scikit-learn
- streamlit
- plotly

## License

MIT License