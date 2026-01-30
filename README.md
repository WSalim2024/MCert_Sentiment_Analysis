# 🎯 Sentiment Analysis AI

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.0+-yellow.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

---

## 📋 Overview

**MCert Sentiment Analysis AI** is a sophisticated Natural Language Processing (NLP) classifier built with Python and Streamlit. This application leverages state-of-the-art transformer models from Hugging Face to perform real-time sentiment analysis on text inputs, providing instant classification with confidence scoring through an intuitive "Cockpit" user interface.

---

## ✨ Key Features

- 🚀 **Real-time Classification** - Instant sentiment analysis with sub-second response times
- 📊 **Confidence Scoring** - Precise probability percentages for each prediction
- 📁 **CSV History Logging** - Automatic recording of all analyses with timestamps
- 🎮 **Interactive "Cockpit" UI** - Engaging interface with simulated processing delays for enhanced user experience
- 🔄 **Batch Processing** - Analyze multiple texts efficiently
- 💾 **Export Functionality** - Download analysis history for further processing

---

## 🎓 What This Project Is About?

This project serves as a practical implementation of the **"Implementing Sentiment Analysis"** activity from the MCert curriculum. It demonstrates the application of modern NLP techniques and transformer architectures in a production-ready web application format. The project bridges theoretical machine learning concepts with hands-on software development, showcasing how pre-trained models can be deployed for real-world text analysis tasks.

---

## 🔍 What It Does?

The MCert Sentiment Analysis AI:

1. **Accepts text input** from users through an intuitive web interface
2. **Processes the input** through a pre-trained BERT (Bidirectional Encoder Representations from Transformers) model
3. **Outputs sentiment labels** - classifying text as either **POSITIVE** or **NEGATIVE**
4. **Provides confidence percentages** - displaying the model's certainty in its predictions (0-100%)
5. **Maintains analysis history** - logging all queries with timestamps and results

---

## 🧠 What Is The Logic?

The application follows a streamlined NLP pipeline:

```
📝 Input Text
    ↓
🔤 Tokenization (WordPiece)
    ↓
🤖 Transformer Model (DistilBERT)
    ↓
📊 Softmax Classification Layer
    ↓
✅ Output (Label + Confidence Score)
```

**Step-by-Step Breakdown:**

1. **Input Reception** - User submits text via Streamlit interface
2. **Preprocessing** - Text is cleaned and prepared for tokenization
3. **Tokenization** - WordPiece tokenizer converts text into model-compatible tokens
4. **Encoding** - Tokens are converted to numerical representations (embeddings)
5. **Inference** - DistilBERT processes the encoded sequence through 6 transformer layers
6. **Classification** - Final layer applies softmax to generate probability distribution
7. **Post-processing** - Results are formatted and displayed with confidence scores

---

## ⚙️ How Does It Work?

**User Workflow:**

1. **User enters text** - Types sentiment-bearing text into the input field or selects an example
2. **App initialization** - Streamlit loads the Hugging Face `pipeline('sentiment-analysis')` on first run
3. **Model inference** - The pre-trained model processes the text through neural network layers
4. **Result computation** - Softmax probabilities are calculated for POSITIVE/NEGATIVE classes
5. **Display output** - Results are rendered in the UI with label, confidence, and timestamp
6. **History logging** - Analysis is automatically saved to CSV for future reference

**Technical Flow:**

```python
from transformers import pipeline

# Pipeline initialization
classifier = pipeline('sentiment-analysis')

# Inference
result = classifier(user_input)
# Returns: [{'label': 'POSITIVE', 'score': 0.9998}]
```

---

## 📦 What Are The Requirements?

### System Requirements

- **Python Version:** 3.8 or higher
- **Operating System:** Windows, macOS, or Linux
- **RAM:** Minimum 4GB (8GB recommended for optimal performance)
- **Storage:** ~2GB for model files and dependencies

### Python Dependencies

- **Streamlit** (>=1.0.0) - Web application framework
- **Transformers** (>=4.0.0) - Hugging Face model library
- **Torch** (>=1.9.0) - PyTorch deep learning framework
- **Pandas** (>=1.3.0) - Data manipulation and CSV handling
- **NumPy** (>=1.21.0) - Numerical computing support

---

## 🏗️ Technical Architecture

### Frontend Layer
- **Framework:** Streamlit
- **Components:** 
  - Text input widgets
  - Button controls
  - Result display panels
  - History data tables
  - CSV download handlers

### Backend Layer
- **Engine:** Hugging Face Transformers (PyTorch backend)
- **Model Loading:** Automatic caching and lazy loading
- **Inference Pipeline:** Optimized for CPU/GPU execution
- **Data Persistence:** CSV-based logging system

### Architecture Diagram

```
┌─────────────────────────────────────┐
│      Streamlit Web Interface        │
│  (User Input + Result Display)      │
└──────────────┬──────────────────────┘
               │
               ↓
┌─────────────────────────────────────┐
│    Hugging Face Pipeline API        │
│  (Abstraction Layer)                │
└──────────────┬──────────────────────┘
               │
               ↓
┌─────────────────────────────────────┐
│   DistilBERT Model                  │
│   (6-layer Transformer)             │
└──────────────┬──────────────────────┘
               │
               ↓
┌─────────────────────────────────────┐
│   Classification Head               │
│   (Softmax → POSITIVE/NEGATIVE)     │
└──────────────┬──────────────────────┘
               │
               ↓
┌─────────────────────────────────────┐
│   Results + CSV Logging             │
└─────────────────────────────────────┘
```

---

## 🤖 Model Specifications

### Base Model
- **Name:** `distilbert-base-uncased-finetuned-sst-2-english`
- **Type:** DistilBERT (Distilled BERT)
- **Architecture:** 6-layer transformer encoder
- **Parameters:** ~67 million
- **Vocabulary Size:** 30,522 tokens

### Training Details
- **Pre-training:** Distilled from BERT-base on English Wikipedia + BookCorpus
- **Fine-tuning Dataset:** SST-2 (Stanford Sentiment Treebank)
- **Fine-tuning Task:** Binary sentiment classification
- **Accuracy:** ~91% on SST-2 test set
- **Inference Speed:** ~30-50ms per sample (CPU)

### Model Capabilities
- ✅ Binary sentiment classification (Positive/Negative)
- ✅ Confidence scoring with calibrated probabilities
- ✅ Handles variable-length inputs (up to 512 tokens)
- ✅ Robust to common typos and informal language

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Language** | Python 3.8+ | Core programming language |
| **Web Framework** | Streamlit | Interactive UI development |
| **ML Framework** | PyTorch | Deep learning computations |
| **NLP Library** | Hugging Face Transformers | Pre-trained model access |
| **Data Processing** | Pandas | CSV handling and data manipulation |
| **Numerical Computing** | NumPy | Array operations |

---

## 📥 Install Dependencies

Create a `requirements.txt` file with the following content:

```txt
streamlit>=1.0.0
transformers>=4.0.0
torch>=1.9.0
pandas>=1.3.0
numpy>=1.21.0
```

Install all dependencies using pip:

```bash
pip install -r requirements.txt
```

**Alternative Installation (Individual Packages):**

```bash
pip install streamlit transformers torch pandas numpy
```

---

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/mcert-sentiment-analysis.git
cd mcert-sentiment-analysis
```

### Step 2: Create Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import streamlit; import transformers; print('Setup successful!')"
```

---

## 🎮 Launching the Cockpit

Start the Streamlit application with the following command:

```bash
streamlit run app.py
```

The application will automatically open in your default web browser at:
```
http://localhost:8501
```

**Alternative Port Configuration:**

```bash
streamlit run app.py --server.port 8080
```

---

## 📖 User Guide

### Getting Started

1. **Launch the Application**
   - Run `streamlit run app.py` in your terminal
   - Wait for the browser window to open automatically

2. **Enter Text for Analysis**
   - **Manual Input:** Type or paste your text into the input field
   - **Quick Examples:** Click one of the "Example" buttons to auto-populate with sample text
     - Positive examples: Product reviews, happy messages
     - Negative examples: Complaints, critical feedback

3. **Run Analysis**
   - Click the **"Run Analysis"** button
   - Watch the simulated processing animation (enhances UX)
   - View results displayed with label and confidence percentage

4. **Interpret Results**
   - **Label:** POSITIVE or NEGATIVE sentiment classification
   - **Confidence:** Percentage (0-100%) indicating model certainty
   - **Timestamp:** Automatic recording of analysis time

5. **View History**
   - Scroll down to see the **Analysis History** section
   - Review all previous analyses in tabular format
   - Download history as CSV using the export button

### Pro Tips

- 💡 Longer, more detailed text generally produces more confident predictions
- 💡 Mixed sentiment texts may show lower confidence scores
- 💡 The model performs best on clear, unambiguous statements
- 💡 Use the history feature to track model performance over multiple queries

---

## ⚠️ Restrictions and Limitations

### Language Support
- ⚠️ **English Only** - The model is optimized exclusively for English text
- ⚠️ Non-English input may produce unreliable or nonsensical results

### Linguistic Challenges
- ⚠️ **Sarcasm Detection** - Heavy sarcasm may be misclassified due to literal interpretation
- ⚠️ **Double Negatives** - Complex grammatical structures can confuse the model
- ⚠️ **Idiomatic Expressions** - Culture-specific phrases may not be properly understood
- ⚠️ **Context Dependency** - Short snippets without context may yield ambiguous results

### Technical Constraints
- ⚠️ **Token Limit** - Maximum input length is 512 tokens (~400-500 words)
- ⚠️ **Binary Classification** - Only supports POSITIVE/NEGATIVE (no neutral category)
- ⚠️ **Domain Specificity** - Best performance on movie reviews and general sentiment

### Performance Notes
- ⚠️ First inference may take longer due to model loading
- ⚠️ CPU-only execution may be slower than GPU-accelerated systems
- ⚠️ Internet connection required for initial model download

---

## ⚖️ Disclaimer

**Educational Use Only**

This application is developed strictly for **educational and demonstration purposes** as part of the MCert curriculum. It is not intended for production deployment or commercial use without proper validation and testing.

**Statistical Nature of AI**

- 📊 Confidence scores represent **statistical probabilities**, not absolute truths
- 📊 Model predictions are based on patterns learned from training data
- 📊 Results should be interpreted as **informed estimates** rather than definitive classifications
- 📊 Always apply human judgment when making decisions based on AI outputs

**Ethical Considerations**

- Users should not rely solely on automated sentiment analysis for critical decisions
- The model may exhibit biases present in its training data
- Results should be validated through multiple sources when stakes are high

---

## 👨‍💻 Author

<div align="center">

### **Waqar Salim**

*Master's Student & IT Professional*

---

[![GitHub](https://img.shields.io/badge/GitHub-WSalim2024-181717?style=for-the-badge&logo=github)](https://github.com/WSalim2024)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/waqar-salim/)

---

## 🧪 Sample Tests and Results

### Test Case 1: Strong Positive Sentiment

**Input:**
```
"I love this product!"
```

**Result:**
- **Label:** POSITIVE
- **Confidence:** 99.98%
- **Interpretation:** Extremely confident positive classification due to strong positive indicator word "love"

---

### Test Case 2: Strong Negative Sentiment

**Input:**
```
"The service was terrible."
```

**Result:**
- **Label:** NEGATIVE
- **Confidence:** 99.91%
- **Interpretation:** Highly confident negative classification driven by explicit negative word "terrible"

---

### Test Case 3: Moderate Positive Sentiment

**Input:**
```
"This is a decent option for the price."
```

**Result:**
- **Label:** POSITIVE
- **Confidence:** 87.32%
- **Interpretation:** Moderate confidence due to mild positive language ("decent") with qualifying context

---

### Test Case 4: Mixed Sentiment (Edge Case)

**Input:**
```
"The food was great, but the service was slow."
```

**Result:**
- **Label:** POSITIVE
- **Confidence:** 64.15%
- **Interpretation:** Lower confidence due to competing positive and negative elements

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Average Accuracy | ~91% (SST-2 benchmark) |
| Average Inference Time | 30-50ms (CPU) |
| Model Size | 255MB |
| Supported Input Length | Up to 512 tokens |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an Issue for bugs and feature requests.

---

## 🙏 Acknowledgments

- **Hugging Face** - For providing the Transformers library and pre-trained models
- **Stanford NLP Group** - For the SST-2 dataset
- **Streamlit** - For the excellent web framework
- **MCert Program** - For the educational curriculum and project guidance

---

## 📚 Additional Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [Streamlit Documentation](https://docs.streamlit.io)
- [DistilBERT Paper](https://arxiv.org/abs/1910.01108)
- [SST-2 Dataset Information](https://nlp.stanford.edu/sentiment/)

---

<div align="center">

**Made with ❤️ for NLP Education**

⭐ Star this repository if you found it helpful!

</div>
