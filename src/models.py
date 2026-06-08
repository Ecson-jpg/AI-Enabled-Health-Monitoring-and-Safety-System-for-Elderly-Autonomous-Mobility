from sklearn.ensemble import IsolationForest
import joblib

def train_anomaly_detector(training_features, contamination=0.05):
    """
    Training an Isolation Forest model on the given data set.
    Contamination is the proportion of outliers expected in the data
    """
    model = IsolationForest(contamination=contamination, random_state=50)
    model.fit(training_features)
    print("Model Training Complete")
    return model

def save_model(model, filepath='src/anomaly_detector.pk1'):
    """
    Saves the Trained Model to the disk so that the hardware can load it later.
    """
    joblib.dump(model, filepath)
    print(f"Model successfully saved to {filepath}")

def load_model(filepath='src/anomaly_detector.pk1'):
    """
    Load the model when we Reach Live Deployment
    """
    return joblib.load(filepath)

