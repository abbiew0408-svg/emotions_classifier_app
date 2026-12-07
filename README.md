# Text Emotion Classification
This project is designed to build an emotion classifier web application. The major function for this application is to identify the emotion embedded in the input text and classify it into six distinct emotions through the baseline and improved model. The repository contains the source code and model artifacts for building the interactive web application that allows users to test these models in real time, compare their predictions and explore their evaluation metrics. 
## Accessibility
The web application is deployed and publicly accessible via Streamlit Community Cloud at https://emotionsclassifierapp-bt3z6omke5mr2cbdbzdik7.streamlit.app
## Local Installation and Modification
While the source code is available in the repository and changes can be made directly by editing the code, you can also install and run the application locally by: 
### 1. Clone the repository
```
git clone https://github.com/abbiew0408-svg/emotions_classifier_app.git
cd emotions_classifier_app
```
### 2. Create a virtual environment
```
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```
### 3. Install the required dependencies
```
pip install -r requirements.txt
```
### 4. Run the Streamlit application
```
streamlit run app.py
```
## AI-Assisted Development 
While the initial UI boilerplate and layout were generated with DeepSeek, the code was subsequently reviewed, tested, and manually modified by the group members. Ensuring correct label mapping, robust input validation (empty and short inputs), and correct file path resolution for cloud deployment.
