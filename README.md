# 🎖️ Military AI Screening System

A deep learning-based system for military candidate fitness screening using sensor data analysis.

## 🚀 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](your-app-url-here)

## 📋 Features

- **Single Candidate Screening**: Test individual candidates with demo data or custom inputs
- **Batch CSV Processing**: Upload and process multiple candidates at once
- **Real-time Predictions**: Instant AI-powered fitness assessments
- **Biomarker Analysis**: Extract key health and performance indicators
- **Role Recommendations**: Get military role suggestions based on fitness levels
- **Risk Assessment**: Identify potential health and performance risks

## 🎯 Model Performance

- **Accuracy**: ~95%
- **Activity Classifications**: 6 types (Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying)
- **Input Features**: 561 sensor measurements
- **Architecture**: 1D Convolutional Neural Network (CNN)

## 🛠️ Technology Stack

- **TensorFlow 2.20**: Deep learning model
- **Streamlit**: Interactive web interface
- **Scikit-learn**: Data preprocessing
- **Pandas/NumPy**: Data manipulation

## 📦 Installation

```bash
pip install -r requirements.txt
```

## 🏃 Run Locally

```bash
streamlit run streamlit_app.py
```

## 📊 Input Format

The system accepts:
1. **Demo Candidates**: Pre-loaded test data
2. **Manual Input**: 561 comma-separated sensor values
3. **CSV Upload**: Batch file with 561 feature columns

### CSV Format

```
candidate_id,feature_1,feature_2,...,feature_561
CAND001,0.123,-0.456,...,0.789
CAND002,0.234,-0.567,...,0.890
```

## 🎓 Model Details

The CNN model was trained on the UCI HAR Dataset:
- Training samples: 7,352
- Test samples: 2,947
- Features: 561 (accelerometer and gyroscope data)

## 📝 License

This project is for educational and demonstration purposes.

## 👨‍💻 Author

Victor Kibenge

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!
