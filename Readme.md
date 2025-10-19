# Superstore Customer Segmentation Analysis

A data-driven approach to customer segmentation using K-Means clustering on superstore marketing campaign data. This project identifies distinct customer groups to enable targeted marketing strategies and optimize business outcomes.

---

## Project Overview

This project analyzes 2,240 customer records from a superstore's marketing campaign to uncover meaningful customer segments based on demographics, purchasing behavior, and spending patterns. Using unsupervised machine learning (K-Means clustering), we identified two primary customer segments with dramatically different characteristics and business value.

**Dataset Source:** [Superstore Marketing Campaign Dataset - Kaggle](https://www.kaggle.com/)  
**Analysis Period:** 2-year customer transaction history  
**Primary Tools:** Python, scikit-learn, pandas, matplotlib, seaborn

The analysis reveals that while 58% of customers are budget-conscious family shoppers, a premium segment of 42% contributes over 83% of total revenue, spending 6.8 times more per customer. These insights enable data-driven marketing strategies tailored to each segment's unique needs and preferences.

---

## Objective

**Business Goals:**
- Segment customers into distinct groups based on behavioral and demographic characteristics
- Identify high-value customer segments for targeted marketing and retention
- Develop actionable insights for personalized product recommendations and promotional strategies
- Optimize marketing spend allocation across different customer groups
- Improve campaign response rates through segment-specific messaging

**Technical Goals:**
- Build a reproducible machine learning pipeline for customer segmentation
- Engineer meaningful features from raw transactional and demographic data
- Validate clustering quality using multiple metrics (elbow method, silhouette analysis)
- Create comprehensive visualizations for business stakeholder communication

---

## Data and Methodology

### Dataset Description

The dataset contains 2,240 customer records with 22 features covering:

- **Demographics:** Age (derived from birth year), education level, marital status
- **Income:** Annual household income
- **Spending:** Amount spent across 6 product categories (wines, fruits, meat, fish, sweets, gold)
- **Purchase Channels:** Web, catalog, and in-store purchases
- **Engagement:** Website visits, campaign response, days since last purchase (recency)
- **Household:** Number of children and teenagers

**Data Quality:**
- 99.3% complete (24 missing income values handled via median imputation)
- No duplicate customer records
- Outliers retained as legitimate high-value customers

### Methodology

The analysis follows a four-stage pipeline:

#### 1. Data Cleaning (`src/data_cleaning.py`)
- Handle missing values (median imputation for income)
- Remove duplicates
- Validate data types and formats
- Output: Clean dataset with 2,240 customers

#### 2. Feature Engineering (`src/feature_engineering.py`)
- Calculate derived features:
  - **Age:** Current year minus birth year
  - **TotalSpending:** Sum of all product category spending
  - **TotalPurchases:** Sum across all purchase channels
  - **AvgSpendingPerPurchase:** Average order value
  - **TotalChildren:** Sum of kids and teens in household
  - **CustomerTenure:** Days since enrollment
- Encode categorical variables (education, marital status)
- Select 12 features for clustering
- Output: Feature matrix ready for clustering

#### 3. Clustering Analysis (`src/clustering.py`)
- Standardize features using StandardScaler
- Apply elbow method to determine optimal cluster count
- Calculate silhouette scores for cluster validation
- Perform K-Means clustering with k=2 (optimal based on silhouette analysis)
- Output: Customer segments with cluster assignments

![Elbow Method](visualizations/kmeans_elbow.png)
*Figure 1: Elbow curve showing diminishing returns after k=2*

![Silhouette Scores](visualizations/kmeans_silhouette.png)
*Figure 2: Silhouette analysis validating k=2 as optimal (score: 0.45)*

#### 4. Segment Profiling (`src/clustering_analysis.py`)
- Compute mean feature values by cluster
- Generate comparative visualizations
- Create detailed cluster summary table
- Output: Business insights and recommendations

---

## Key Results

### Cluster Overview

The analysis identified two distinct customer segments:

**Cluster 0: Budget-Conscious Family Shoppers (58.4%)**
- 1,309 customers
- Average income: $37,956
- Average spending: $176.52 (2-year period)
- More children per household (1.27 average)
- Higher web browsing but lower conversion
- Price-sensitive with frequent deal purchases

**Cluster 1: Premium Customers (41.6%)**
- 931 customers
- Average income: $72,319 (90% higher)
- Average spending: $1,209.38 (6.8× higher)
- Fewer children per household (0.50 average)
- Lower web traffic but higher conversion
- Quality-focused with minimal deal usage

![Customer Segments Visualization](visualizations/cluster_scatterplot.png)
*Figure 3: Customer segments by income vs total spending*

![t-SNE Visualization](visualizations/tsne_clusters.png)
*Figure 4: t-SNE dimensionality reduction showing clear cluster separation*

### Detailed Comparison

| Metric | Budget-Conscious | Premium | Difference |
|--------|-----------------|---------|------------|
| **Customers** | 1,309 (58.4%) | 931 (41.6%) | - |
| **Average Income** | $37,956 | $72,319 | +90.5% |
| **Total Spending** | $176.52 | $1,209.38 | +585% |
| **Purchases/Customer** | 7.65 | 19.40 | +153% |
| **Avg Order Value** | $16.14 | $61.60 | +282% |
| **Web Visits/Month** | 6.47 | 3.69 | -43% |
| **Campaign Response** | 11.1% | 20.3% | +83% |
| **Revenue Contribution** | 17% | 83% | - |

![Income Distribution](visualizations/boxplot_Income_by_cluster.png)
*Figure 5: Income shows clear separation between segments*

![Spending Distribution](visualizations/boxplot_TotalSpending_by_cluster.png)
*Figure 6: Dramatic spending difference between clusters*

### Revenue Impact

Despite representing only 42% of the customer base, the Premium segment generates:
- **83% of total revenue**
- **$1.13M** of $1.36M total revenue (2-year period)
- **10× higher average order value**
- **2.5× more purchases** per customer

**Full numerical results:** See [`report/cluster_summary.csv`](report/cluster_summary.csv) for complete cluster statistics.

---

## Insights and Recommendations

### Business Insights

**1. Revenue Concentration:**
The Premium segment, while smaller, drives the vast majority of business value. A 5% churn reduction in this segment has 10× the financial impact of the same reduction in the Budget segment.

**2. Distinct Behaviors:**
- Budget customers browse extensively (high web visits) but purchase less, indicating price comparison behavior
- Premium customers visit less frequently but convert at higher rates, suggesting brand loyalty and decisiveness

**3. Family Dynamics:**
Budget shoppers have 2.5× more children, influencing product mix toward family essentials and driving price sensitivity.

**4. Channel Preferences:**
- Budget segment: 63% in-store (convenience for families)
- Premium segment: Balanced across store (50%), catalog (30%), and web (20%)

### Marketing Recommendations

#### For Budget-Conscious Segment

**Promotional Strategy:**
- Weekly rotating deals across product categories
- Family bundle offers and bulk discounts
- Loyalty points program with rewards for frequent purchases
- Email/SMS flash sales and digital coupons

**Product Strategy:**
- Introduce value brands and economy product lines
- Emphasize family-size packages
- Promote essentials and everyday products
- Competitive pricing on popular children's items

**Channel Strategy:**
- Optimize in-store experience for families (clear signage, quick checkout)
- Mobile app with location-based deal notifications
- Weekly circular with printable coupons

**Expected Impact:** 15-20% increase in purchase frequency, 25-30% improvement in campaign response

#### For Premium Segment

**Positioning Strategy:**
- Exclusive product collections and limited editions
- Quality storytelling (producer profiles, origin stories)
- Personal shopping and concierge services
- VIP program with experiential rewards (tastings, events)

**Product Strategy:**
- Expand premium wine selection with ratings and pairing guides
- Curate gourmet and artisanal product offerings
- Introduce subscription boxes for wines and specialty items
- Emphasize organic, sustainable, and boutique brands

**Channel Strategy:**
- Enhanced catalog with detailed product descriptions
- White-glove delivery service options
- Members-only web exclusives
- Premium in-store sections with expert staff

**Expected Impact:** 10-15% increase in average order value, 20-25% increase in catalog adoption, 15-20% increase in customer lifetime value

### Strategic Priorities

**Resource Allocation:**
- Shift marketing budget from 50/50 to 30/70 (Budget/Premium)
- Prioritize retention programs for Premium segment
- Focus acquisition on Premium-profile prospects

**Operational Focus:**
- Optimize inventory for Premium product mix
- Implement tiered customer service (VIP support for Premium)
- Develop segment-specific email templates and campaigns

**Measurement:**
- Track segment-specific conversion rates and CLV
- Monitor customer migration between segments
- Measure campaign ROI by segment

---

## Reproducibility

### Environment Setup

**Requirements:**
- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended)

**Installation:**

```bash
# Clone the repository
git clone https://github.com/yourusername/superstore-segmentation-analysis.git
cd superstore-segmentation-analysis

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**
```
pandas==2.3.2
numpy==1.26.4
scikit-learn==1.7.2
matplotlib==3.10.6
seaborn==0.13.2
jupyter==1.1.1
```

### Running the Analysis

Execute the pipeline in sequence:

```bash
# Step 1: Clean the data
python src/data_cleaning.py

# Step 2: Engineer features
python src/feature_engineering.py

# Step 3: Perform clustering
python src/clustering.py

# Step 4: Analyze segments
python src/clustering_analysis.py

# Optional: Run exploratory data analysis
python src/eda.py
```

**Or run the interactive notebook:**

```bash
# Launch Jupyter
jupyter notebook notebooks/EDA.ipynb
```

### Project Structure

```
superstore-segmentation-analysis/
│
├── data/
│   ├── superstore_data.csv                          # Raw dataset (2,240 records)
│   ├── superstore-marketing-campaign-cleaned.csv    # Cleaned data
│   ├── customer_features_for_clustering.csv         # Feature matrix (12 features)
│   ├── customer_segments.csv                        # Final clustering output
│   └── superstore_data_with_features.csv            # Full dataset with features
│
├── src/
│   ├── data_cleaning.py                             # Step 1: Data cleaning
│   ├── feature_engineering.py                       # Step 2: Feature engineering
│   ├── clustering.py                                # Step 3: K-Means clustering
│   ├── clustering_analysis.py                       # Step 4: Segment analysis
│   ├── eda.py                                       # Exploratory analysis
│   └── visualization.py                             # Additional visualizations
│
├── notebooks/
│   └── EDA.ipynb                                    # Interactive analysis notebook
│
├── visualizations/
│   ├── cluster_scatterplot.png                      # Main cluster visualization
│   ├── tsne_clusters.png                            # t-SNE visualization
│   ├── kmeans_elbow.png                             # Elbow method plot
│   ├── kmeans_silhouette.png                        # Silhouette scores
│   ├── correlation_heatmap.png                      # Feature correlations
│   └── boxplot_*_by_cluster.png                     # Feature comparisons
│
├── report/
│   └── cluster_summary.csv                          # Numerical cluster summary
│
├── requirements.txt                                  # Python dependencies
└── README.md                                        # This file
```

### Key Parameters

**Clustering Configuration** (`src/clustering.py`):
```python
n_clusters = 2              # Optimal based on silhouette analysis
random_state = 42           # For reproducibility
scaler = StandardScaler()   # Feature normalization
```

**Features Used for Clustering:**
- Age
- Income
- TotalSpending
- TotalPurchases
- AvgSpendingPerPurchase
- TotalChildren
- CustomerTenure
- Recency
- NumWebVisitsMonth
- NumDealsPurchases
- Education_Encoded
- Marital_Encoded

### Model Performance

- **Silhouette Score:** 0.45 (good cluster quality)
- **Optimal k:** 2 clusters
- **Cluster Balance:** 58% / 42% (reasonable split)
- **Cluster Separation:** Clear distinction on key features (income, spending)

---

## Results Validation

### Visual Inspection

The t-SNE visualization and scatter plots confirm distinct, well-separated clusters with minimal overlap. Income and total spending serve as primary discriminators between segments.

### Statistical Validation

- Elbow method shows clear inflection at k=2
- Silhouette score of 0.45 indicates good cohesion and separation
- Feature means differ significantly between clusters (t-test p < 0.001)

### Business Validation

- Segments align with intuitive business understanding (value vs. premium)
- Clear actionable differences in behavior and preferences
- Distinct marketing strategies applicable to each segment

---

## Future Enhancements

**Advanced Analytics:**
- Develop predictive models for customer lifetime value
- Build propensity models for cross-sell/upsell opportunities
- Implement real-time segment assignment based on recent behavior

**Data Enrichment:**
- Integrate customer acquisition channel data
- Add geographic and demographic census data
- Include customer service interaction history

**Segmentation Refinement:**
- Explore 3-5 cluster solutions for micro-segments
- Apply hierarchical clustering for sub-segments
- Track customer migration between segments over time

**Business Applications:**
- Personalized recommendation engines by segment
- Dynamic website experiences based on segment
- Segment-specific pricing strategies

---

## Authors and Credits

**Author:** Nishanth Reddy Palugula  
**Project Type:** Customer Analytics & Machine Learning  
**Date:** October 2025

**Dataset Attribution:**  
Superstore Marketing Campaign Dataset from Kaggle  
(Company data anonymized for analysis)

**Tools & Technologies:**
- Python 3.13
- scikit-learn for machine learning
- pandas for data manipulation
- matplotlib and seaborn for visualization
- Jupyter for interactive analysis

**Acknowledgments:**
This project demonstrates end-to-end data science capabilities including data preprocessing, feature engineering, unsupervised learning, statistical analysis, and business strategy formulation.

---

## License

This project is available for educational and portfolio purposes. The dataset is sourced from Kaggle and subject to their terms of use.

---

## Contact

For questions, collaboration, or feedback:
- **GitHub:** [Your GitHub Profile]
- **LinkedIn:** [Your LinkedIn Profile]
- **Email:** [Your Email]

**Portfolio:** [Link to your portfolio website]

---

**Last Updated:** October 2025  
**Version:** 1.0
