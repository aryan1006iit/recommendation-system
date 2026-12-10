
# Amazon Apparel Recommendation System

A content-based recommendation engine that suggests visually and textually similar apparel products using Amazon apparel data.

The project compares product titles, brands, colors, and VGG16 image features to rank the most relevant recommendations for a given product.

## Features

- Text preprocessing and exploratory data analysis.
- TF-IDF and weighted Word2Vec title representations.
- One-hot encoding for brand and color features.
- VGG16 bottleneck feature extraction for apparel images.
- Euclidean and cosine-based similarity calculations.
- Weighted combinations of text and image features.
- Product recommendations with titles, images, and Amazon URLs.
- PDF exports of all notebooks.

## Project Structure

```text
Amazon-Apparel-Recommendation-System/
│
├── 1. Data Analysis & Basic Models.ipynb
├── 1. Data Analysis & Basic Models.pdf
│
├── 2. Extracting Image features using CNN.ipynb
├── 2. Extracting Image features using CNN.pdf
│
├── 3. Combined Features & Weighted Similarity Models.ipynb
├── 3. Combined Features & Weighted Similarity Models.pdf
│
├── .gitattributes
└── README.md
```

## How It Works

The recommendation system follows three main stages:

### 1. Data Analysis and Basic Models

- Product data cleaning and preprocessing.
- Exploratory data analysis.
- Text preprocessing and feature extraction.
- TF-IDF and weighted Word2Vec representations.

### 2. Image Feature Extraction Using CNN

- Uses a pretrained VGG16 model to extract visual features from apparel images.
- Generates 25,088-dimensional feature vectors for each image.
- Calculates Euclidean distances to identify visually similar products.

### 3. Combined Features and Weighted Similarity

Combines multiple product features to generate relevant recommendations:

- **Product Titles:** IDF-weighted Word2Vec representations.
- **Brand:** One-hot encoded brand features.
- **Color:** One-hot encoded color features.
- **Images:** VGG16 extracted image features.

Weighted similarity scores are calculated and combined to rank the closest matching apparel products.

## Dataset and Generated Files

The notebooks reference an external Google Drive directory:

```text
drive/My Drive/ML_data/
│
├── 16k_apperal_data
├── 16k_apperal_data_preprocessed
├── 16k_data_cnn_features.npy
├── 16k_data_cnn_feature_asins.npy
└── word2vec_model
```

**Note:** The dataset and generated model artifacts are not included in this repository because of their size.

The notebooks also expect a local `workshop/` directory containing preprocessed data and extracted CNN features.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy and Pandas
- Scikit-learn
- Gensim
- NLTK
- Keras
- VGG16 (ImageNet pretrained model)
- TensorFlow / Theano
- Matplotlib and Seaborn
- Plotly
- Pillow
- BeautifulSoup
- Google Colab

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/apresswala52/Amazon-Apparel-Recommendation-System.git

cd Amazon-Apparel-Recommendation-System
```

### 2. Install Dependencies

No pinned `requirements.txt` is currently included.

Install the required packages using:

```bash
python -m pip install --upgrade pip

python -m pip install jupyter numpy pandas matplotlib requests pillow beautifulsoup4 nltk scikit-learn scipy seaborn gensim plotly keras tensorflow
```

Download the required NLTK resources:

```bash
python -m nltk.downloader stopwords punkt
```

**Compatibility Note:** The notebooks use APIs and imports from older Keras, Theano, and Python 3.7-era environments. Running them with modern versions may require compatibility adjustments or a legacy environment.

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. `1. Data Analysis & Basic Models.ipynb`
2. `2. Extracting Image features using CNN.ipynb`
3. `3. Combined Features & Weighted Similarity Models.ipynb`

### 4. Google Colab Setup

Alternatively, upload the notebooks to Google Colab and mount Google Drive:

```python
from google.colab import drive

drive.mount('/content/drive')
```

Update the notebook paths according to your dataset location.

## Example Usage

In the third notebook, `3. Combined Features & Weighted Similarity Models.ipynb`, use the `all_features()` function to generate product recommendations.

```python
all_features(
    doc_id=12566,
    wt=5,   # Title similarity weight
    wb=5,   # Brand similarity weight
    wc=5,   # Color similarity weight
    wi=5,   # Image similarity weight
    num_results=20
)
```

The function displays the closest apparel products along with:

- Product images.
- Product titles.
- Similarity values.
- Amazon product URLs.

The weights can be adjusted to control the relative importance of textual, brand, color, and visual similarity.

## Notes

- The image feature extraction notebook downloads pretrained VGG16 weights from ImageNet.
- Some image URLs and Amazon product links may no longer be available.
- The notebooks contain previously executed outputs and should be reviewed before reuse.
- The dataset and generated feature files must be downloaded or recreated separately.
- This project is primarily a research and demonstration project rather than a standalone installable application.

## Author

**Aryan Singh**
