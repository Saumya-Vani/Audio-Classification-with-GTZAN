# Audio Genre Classification & Music Recommendation System

A comprehensive machine learning system that automatically classifies music genres using deep learning and provides intelligent music recommendations. This project demonstrates advanced audio processing, feature engineering, and multi-model ensemble approaches for music genre classification.

## Features

- **Multi-Genre Classification**: Automatically identifies 10 different music genres
- **Advanced Feature Extraction**: MFCC, Chroma, Spectral Contrast, and Tonnetz features
- **Multiple ML Models**: RNN, LSTM, Conv1D+BiLSTM, MLP, and Ensemble approaches
- **Data Augmentation**: 5x augmented dataset for improved model robustness
- **Interactive Web App**: Streamlit-based interface for real-time predictions
- **Spotify Integration**: Music recommendations based on predicted genres
- **Performance Analytics**: Comprehensive model comparison and visualization

## Supported Genres

The system can classify the following 10 music genres:

- Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock

## Project Architecture

```
├── Data Processing
│   ├── Audio loading and preprocessing
│   ├── Feature extraction (65 handcrafted features)
│   ├── Data augmentation (5x expansion)
│   └── Spectrogram generation
├── Machine Learning Models
│   ├── SimpleRNN, LSTM, Conv1D+BiLSTM
│   ├── MLP with handcrafted features
│   ├── Ensemble (MLP + BiLSTM)
│   └── Hyperparameter-tuned MLP
└── Web Application
    ├── Audio upload/recording
    ├── Real-time genre prediction
    ├── Audio visualization
    └── Spotify recommendations
```

## Model Performance

| Model                       | Validation Accuracy | Key Features                              |
| --------------------------- | ------------------- | ----------------------------------------- |
| **Tuned MLP**               | **99.10%**          | Best performer, optimized hyperparameters |
| **Ensemble (MLP + BiLSTM)** | 84.40%              | Combined predictions for robustness       |
| **Conv1D + BiLSTM**         | 43.00%              | Hybrid CNN-RNN architecture               |
| **LSTM**                    | 42.00%              | Sequential modeling                       |
| **SimpleRNN**               | 35.00%              | Basic recurrent network                   |

## Quick Start

### Prerequisites

- Python 3.9 or higher
- 8GB+ RAM (for model training)
- Internet connection (for dataset download)

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/audio-genre-classification.git
cd audio-genre-classification
```

2. **Create virtual environment**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Usage

#### 1. **Data Preparation & Feature Extraction**

```bash
jupyter notebook data_preparation_and_feature_extraction_MLP.ipynb
```

- Downloads GTZAN dataset (1000 audio files)
- Extracts 65 handcrafted features
- Generates augmented dataset (5x expansion)
- Creates spectrograms and saves features

#### 2. **Model Training & Evaluation**

```bash
jupyter notebook Audio_Classification.ipynb
```

- Trains multiple deep learning architectures
- Compares model performance
- Saves best models and preprocessing tools
- Generates performance visualizations

#### 3. **Launch Web Application**

```bash
streamlit run recommendation_app.py
```

- Opens interactive web interface
- Upload/record audio for classification
- View predictions and recommendations

## Technical Details

### Feature Extraction Pipeline

The system extracts **65 handcrafted features** from each audio file:

- **MFCCs (40 features)**: Mel-frequency cepstral coefficients for spectral characteristics
- **Chroma (12 features)**: Harmonic content and pitch class distribution
- **Spectral Contrast (7 features)**: Spectral peak vs. valley analysis
- **Tonnetz (6 features)**: Harmonic relationships and chord progressions

### Data Augmentation Strategy

Each audio file is augmented 5 times using:

- **Time Stretching**: ±20% speed variation
- **Pitch Shifting**: ±3 semitone shifts
- **Noise Addition**: Random Gaussian noise (0.001-0.01 factor)
- **Time Shifting**: Random temporal offsets

### Model Architectures

#### **Tuned MLP (Best Performer)**

```
Input (65 features) → Dense(128, ReLU) → Dropout(0.2) →
Dense(10, Softmax) → Output
```

#### **Conv1D + BiLSTM**

```
Input → Conv1D(64, kernel=3) → MaxPooling1D →
Bidirectional LSTM(128) → Dense layers → Output
```

#### **Ensemble Approach**

Combines predictions from MLP and BiLSTM models using weighted averaging for improved robustness.

## Project Structure

```
audio-genre-classification/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── data_preparation_and_feature_extraction_MLP.ipynb  # Data processing
├── Audio_Classification.ipynb             # Model training
├── recommendation_app.py                  # Streamlit web app
├── models/                                # Trained models
│   ├── best_mlp_model.h5                 # Best performing model
│   ├── ensemble_mlp_model.h5             # Ensemble MLP
│   ├── ensemble_bilstm_model.h5          # Ensemble BiLSTM
│   ├── label_encoder.joblib              # Label encoder
│   └── scaler.joblib                     # Feature scaler
├── graphs/                                # Training visualizations
├── sample_audio/                          # Example audio files
├── augmented_features.csv                 # Extracted features
├── sequence_features.csv                  # Sequential features
└── mlp_features.csv                       # MLP-specific features
```

## Web Application Features

### **Audio Input Methods**

- **File Upload**: Support for WAV, MP3, and other audio formats
- **Real-time Recording**: Direct microphone input for instant classification
- **Sample Audio**: Built-in examples for testing

### **Visualization Tools**

- **Waveform Display**: Time-domain audio representation
- **Mel Spectrogram**: Frequency-time visualization
- **Chroma Features**: Harmonic content analysis

### **Prediction & Recommendations**

- **Genre Classification**: Real-time prediction with confidence scores
- **Spotify Integration**: Music recommendations based on predicted genre
- **Similar Tracks**: Find similar music using Spotify's API

## Research & Development

This project explores several advanced concepts in audio machine learning:

- **Feature Engineering**: Handcrafted vs. learned representations
- **Model Architecture**: RNN vs. CNN vs. MLP comparisons
- **Ensemble Methods**: Combining multiple models for better performance
- **Data Augmentation**: Improving model robustness through synthetic data
- **Real-time Processing**: Low-latency audio classification

## Performance Analysis

### **Training Metrics**

- **Dataset Size**: 1000 original + 5000 augmented = 6000 total samples
- **Feature Dimension**: 65 handcrafted features per sample
- **Training Time**: ~2-3 hours for complete pipeline
- **Memory Usage**: ~8GB RAM for model training

### **Model Convergence**

- **Tuned MLP**: Converges in ~15-20 epochs
- **Ensemble Models**: Stable performance across epochs
- **RNN Variants**: Require careful hyperparameter tuning
