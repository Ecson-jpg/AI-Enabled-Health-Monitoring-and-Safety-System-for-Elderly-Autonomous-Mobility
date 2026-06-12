# TASH Project 7

## Problem Definition | Week 1

## Architecture & Scenario Design | Weeks 2-4

### Contents:
- [System Architecture](#system-architecture)
- [Sensing Modality Selection](#sensing-modality-selection)
- [Dataset Identification](#dataset-identification)
- [Data Pipeline Definition](#data-pipeline-definition)

### System Architecture
Designing a Map of how all the pieces of the project will communicate. **Define** a flow of information from start to finish.

#### Steps:
- Map out how the hardware (sensors) connects to the software (AI model)
- Map out how the software connects to the output (emergency response)

#### Example:
1. Sensor Data
2. In-Vehicle Computer
3. AI Decision Engine
4. Output Alert to Hospital/Car Routing

### Sensing Modality Selection
List of the sensors the system will use, justification for each choice.

#### Sensors:
- Wrist Wearable (Heartrate)
- Visual Cameras (Posture)
- Physical Vehicle Sensors (Seat Pressure)

#### Hardware Specifications:
- **Wrist Wearable:** HealthyPi Move (ECG, Heart Rate, SpO2 Sensors)
- **Camera:** Luxonis Oak-D (A00110-INTL)
- **Vehicle Sensors:**
- **Processing Unit:**

#### Validity: 
Based on sensor combination and the implementation of condidence intervals, we can predict three different states. The states are **Normal**, **Warning**, and **Emergency**, these states will be used in considering the current risk of the subject.

### Dataset Identification
Use manual review and **Agentic** tools to find public datasets for:
- Physiological signals: ECG, HR, SpO₂, respiration
- Wearables: smartwatch and motion data
- Vision: posture, facial cues, alertness
- Vehicle/passenger monitoring: drowsiness and inactivity

### Data Pipeline Definition
Must clean and orginize the data before having an AI model try to process it. 

#### Steps:
- Data Cleaning:
    - Filter out noise (interferences)
- Synchronization:
    - **MUST** align the sensors, so that the AI can look at the sensors at the same time
- Feature Extraction:
    - Pulling out the specific data points that the AI actually cares about (pulling out heartrate from the raw ECG wave)

## Model Devolpment | Weeks 5-6

### Contents:
- [Implement Baseline ML Models](#implement-baseline-ml-models)
- [Define Risk Thresholds](#define-risk-thresholds)
- [Develop Decision Logic Engine](#develop-decision-logic-engine)

### Implement Baseline ML Models
Very simple draft, making sure our concept actually works. Before attempting to advance to the more complex parts of the project.

#### Steps:
- Write initial code to train models using datasets from week 2
- Begin simple testing, using sperate baseline models for each modality.

#### Example:
- Implementation of a Convolutional Neural Network for the Classification of images from camera ("Sitting upright" vs. "Slumped over")
- Implementation of a standard anomaly detection algorithm to flag unusual heart spikes from a wearable device

### Define Risk Thresholds
Teach the AI model how to understand its numbers (output), as they don't understand what is medically dangerous. 

#### Steps:
- Set hard numerical limits based on medical reality, especially tailored to **elderly** passengers. 

#### Example:
- Define code stating that a Heart Rate dropping below 45 BPM or exceeding 130 BPM while seated crosses a "Risk Threshold." Or, that a passenger remaining motionless in a collapsed posture for more than 5 seconds crosses a critical threshold.

### Develop Decision Logic Engine
The decision logic is the "brain" of the individual ML models, it also looks at the entire picture. It's the system that will prevent false alarms by combining the different sensors.

#### Steps:
- Build a rule-based system that evaluates the outputs of your baseline models and the risk thresholds.

#### Examples:
- **IF** Camera Model detects *"Slumped Posture"* **AND** Wearable Model detects "*Heart Rate* < *45*" -> **THEN** Trigger Level 3 Emergency Response.
- **IF** Wearable Model detects *"SpO2* < *90%*" **BUT** Camera Model detects *"Normal Posture"* -> **THEN** Trigger Level 1 Warning (increase sensor polling rate, do not call ambulance yet).
