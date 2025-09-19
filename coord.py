# CORD-19 Metadata Analysis & Streamlit App
# -----------------------------------------
# This script performs data loading, cleaning, exploration,
# visualization, and provides a Streamlit app for interactivity.

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import re
import streamlit as st

# ---------------------------
# Part 1: Load & Explore Data
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("c:/Users/Hp/Downloads/coord.csv")
    st.write("### Raw Data Preview")
    st.dataframe(df.head())

    st.write("Shape:", df.shape)
    st.write("Column types:", df.dtypes)
    st.write("Missing values:", df.isnull().sum())

    return df

df = load_data()

# ---------------------------
# Part 2: Cleaning & Prep
# ---------------------------
def clean_data(df):
    # Drop columns with >70% missing
    missing_percent = df.isnull().mean() * 100
    to_drop = missing_percent[missing_percent > 70].index
    df = df.drop(columns=to_drop)

    # Convert publish_time to datetime
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors="coerce")

    # Drop rows without publish_time
    df = df.dropna(subset=['publish_time'])

    # Extract year
    df['year'] = df['publish_time'].dt.year

    # Abstract word count
    df['abstract_word_count'] = df['abstract'].fillna("").apply(lambda x: len(x.split()))

    return df

df_clean = clean_data(df)

# ---------------------------
# Part 3: Analysis & Plots
# ---------------------------
def analysis(df):
    # Publications per year
    year_counts = df['year'].value_counts().sort_index()

    # Top journals
    top_journals = df['journal'].value_counts().head(10)

    # Word frequencies in titles
    titles = " ".join(df['title'].dropna().astype(str))
    words = re.findall(r'\w+', titles.lower())
    word_freq = Counter(words).most_common(20)

    return year_counts, top_journals, words

year_counts, top_journals, words = analysis(df_clean)

# ---------------------------
# Part 4: Streamlit Dashboard
# ---------------------------
st.title("CORD-19 Data Explorer")
st.write("Interactive exploration of COVID-19 research metadata.")

# Year range filter
years = df_clean['year'].dropna().astype(int)
min_year, max_year = years.min(), years.max()
year_range = st.slider("Select Year Range", int(min_year), int(max_year), (2020, 2021))

# Filter data
df_filtered = df_clean[(df_clean['year'] >= year_range[0]) & (df_clean['year'] <= year_range[1])]

# Publications by year
st.subheader("Publications by Year")
year_counts_filtered = df_filtered['year'].value_counts().sort_index()
st.bar_chart(year_counts_filtered)

# Top journals
st.subheader("Top Journals")
top_journals_filtered = df_filtered['journal'].value_counts().head(10)
st.bar_chart(top_journals_filtered)

# Word cloud
st.subheader("Word Cloud of Paper Titles")
titles_filtered = " ".join(df_filtered['title'].dropna().astype(str))
if titles_filtered.strip():
    wc = WordCloud(width=800, height=400, background_color="white").generate(titles_filtered)
    st.image(wc.to_array(), caption="Frequent Words in Titles")

# Show sample data
st.subheader("Sample Data")
st.dataframe(df_filtered.head(20))

# ---------------------------
# Part 5: Reflection Notes
# ---------------------------
st.write("## Notes & Reflection")
st.write("""
- The dataset contained many missing values, especially in metadata fields.
- After cleaning, publication year and journal information were most useful.
- Trends show a huge spike in publications around 2020 due to COVID-19.
- Streamlit widgets (slider, charts) make exploration interactive.
- Word cloud highlights frequent terms like 'covid', 'coronavirus', 'sars'.
""")
