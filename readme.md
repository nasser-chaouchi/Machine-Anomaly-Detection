# Machine Anomaly Detection

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1-red)](https://pytorch.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.25-lightblue)](https://streamlit.io/)

## Project Overview

This project focuses on **predicting anomalies in industrial pump sensors** using LSTM Autoencoders. Detecting abnormal behavior early allows maintenance teams to act **before costly failures occur**, minimizing downtime and production loss.  

- **Dataset:** [Pump Sensor Data (Kaggle)](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)  
- **Goal:** Identify potential machine failures in advance using sensor readings.  

## Business Impact

- **Proactive maintenance:** Detect issues up to **2 hours in advance**.  
- **Cost savings:** Avoid unexpected breakdowns and reduce repair costs.  
- **Operational efficiency:** Increase uptime and reliability of equipment.  

## Installation and Running the Application

### 1. Clone the project
```bash
git clone https://github.com/your-username/machine-anomaly-detection.git
cd machine-anomaly-detection
```

### 2. Create a Python environment
```bash
python -m venv venv
source venv/bin/activate      # Linux / Mac
venv\Scripts\activate         # Windows
```


### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application
```bash
streamlit run app/app.py
```

### 5. Test the application

A sample CSV is provided: "./data/sensor_subset.csv". Upload this file in the app to test anomaly detection.

You can also upload your own sensor CSV files (ensure the column structure matches the expected format).


## Approach

1. **Data Preprocessing**
   - Handle missing values (`ffill`) and remove irrelevant columns (`sensor_15`, `sensor_50`, `Unnamed: 0`).  
   - Encode machine states into two classes: `0 = NORMAL`, `1 = ANOMALY`.  
   - Scale features and reduce dimensionality with **PCA** to retain 90% variance.  

2. **Sequence Generation**
   - Create sequences of sensor readings (`SEQ_LEN = 60` and `SEQ_LEN = 120`) to capture temporal patterns.  

3. **Modeling**
   - **LSTM Autoencoder:** Learns normal behavior and reconstructs sequences.  
   - Anomalies detected when reconstruction error exceeds a threshold (97ᵉ percentile).  

4. **Evaluation**
   - Metrics: Precision, Recall, F1-score, Accuracy, AUPR.  
   - Comparison shows **SEQ_LEN = 120** provides better recall and F1-score for anomaly detection.  

## Results

- **SEQ_LEN = 60:** F1-score (Anomaly) = 0.65, AUPR = 0.45  
- **SEQ_LEN = 120:** F1-score (Anomaly) = 0.78, AUPR = 0.635 → chosen as final model  

## Usage

The final model can predict whether a machine is likely to fail within the next 2 hours based on sensor data sequences. Ideal for industrial IoT applications and predictive maintenance solutions.  

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---
---
**Nasser Chaouchi** - *Data Scientist*