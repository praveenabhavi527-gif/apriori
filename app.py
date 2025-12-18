import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --- PAGE CONFIG ---
st.set_page_config(page_title="Market Basket Analyzer", layout="wide", page_icon="🛒")

# --- CUSTOM CSS FOR DESIGN ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Analysis Configuration")
min_support = st.sidebar.slider("Minimum Support", 0.001, 0.050, 0.003, step=0.001, help="Frequency of itemset in the dataset")
metric = st.sidebar.selectbox("Evaluation Metric", ["lift", "confidence", "support"])
min_threshold = st.sidebar.slider(f"Minimum {metric.capitalize()}", 0.1, 10.0, 1.0, step=0.1)

st.sidebar.divider()
st.sidebar.info("Upload your 'Market_Basket_Optimisation.csv' to get started.")

# --- MAIN UI ---
st.title("🛒 Market Basket Optimisation")
st.markdown("Analyze customer purchasing patterns using the **Apriori Algorithm**.")

uploaded_file = st.file_uploader("Upload Transaction Dataset (CSV)", type="csv")

if uploaded_file is not None:
    # 1. Load Data
    dataset = pd.read_csv(uploaded_file, header=None)
    
    # 2. Preprocessing
    with st.spinner('Processing transactions...'):
        transactions = []
        for i in range(len(dataset)):
            transactions.append([str(dataset.values[i, j]) for j in range(dataset.shape[1]) if str(dataset.values[i, j]) != 'nan'])
        
        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        df = pd.DataFrame(te_array, columns=te.columns_)

    # 3. Algorithm Execution
    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    
    if rules.empty:
        st.warning("⚠️ No rules found with the current thresholds. Try lowering the Support or Threshold.")
    else:
        # --- METRICS BAR ---
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Transactions", len(dataset))
        col2.metric("Frequent Itemsets", len(frequent_itemsets))
        col3.metric("Rules Generated", len(rules))

        # --- TABS FOR ORGANIZATION ---
        tab1, tab2, tab3 = st.tabs(["📊 Visual Analysis", "📜 Association Rules", "📋 Raw Data"])

        with tab1:
            st.subheader("Support vs Lift (Colored by Confidence)")
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            scatter = ax1.scatter(rules['support'], rules['lift'], 
                                  c=rules['confidence'], cmap='viridis', s=50, alpha=0.6)
            plt.colorbar(scatter, label='Confidence', ax=ax1)
            ax1.set_xlabel('Support')
            ax1.set_ylabel('Lift')
            ax1.set_title('Apriori Rules Distribution')
            st.pyplot(fig1)

            st.subheader("Top 10 Rules by Lift")
            top_rules = rules.sort_values('lift', ascending=False).head(10)
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            # Formatting labels for the bar chart
            labels = [str(list(x)) for x in top_rules['antecedents']]
            ax2.bar(labels, top_rules['lift'], color='#4e79a7')
            plt.xticks(rotation=45, ha='right')
            ax2.set_ylabel('Lift Score')
            st.pyplot(fig2)

        with tab2:
            st.subheader("Detailed Association Rules")
            # Cleaning up display for the table
            display_rules = rules.copy()
            display_rules['antecedents'] = display_rules['antecedents'].apply(lambda x: list(x))
            display_rules['consequents'] = display_rules['consequents'].apply(lambda x: list(x))
            st.dataframe(display_rules.sort_values('lift', ascending=False), use_container_width=True)

        with tab3:
            st.subheader("Processed Transaction Matrix")
            st.dataframe(df.head(100), use_container_width=True)

else:
    # Landing Page State
    st.image("https://images.unsplash.com/photo-1542838132-92c53300491e?auto=format&fit=crop&q=80&w=1000", use_column_width=True)
    st.info("Please upload a CSV file to begin analysis.")
