
# Agentic Machine Learning Interface
A full-stack GenAI application that bridges the gap between Large Language Models (LLMs) and classical Machine Learning. This project enables a local LLM (Mistral) to autonomously train, evaluate, and query Scikit-Learn models using custom Python tools and a Flask-based web interface.
## Core Architecture
The system follows an Agentic Workflow rather than a standard chatbot pattern. The LLM does not "guess" answers; instead, it identifies intent and executes specific Python functions to interact with data.

* Generative Layer: Ollama (Mistral-7B)
* Orchestration: LangChain Tool-Calling API
* ML Engine: Scikit-Learn (Random Forest Classifier)
* Data Processing: Pandas & NumPy
* Backend: Flask (Python)
* Frontend: Tailwind CSS & Vanilla JavaScript

## Technical Features1. Dynamic Tool Integration
The LLM is provided with a dictionary of Python tools. When a user requests a model training or a prediction, the LLM generates a JSON payload containing the necessary arguments to trigger:

* train_ml_model: Handles automated CSV loading, categorical feature encoding, and model fitting.
* predict_value: Processes new observations through the existing pipeline to return inference results.

2. Automated Preprocessing Pipeline
To ensure mathematical compatibility between raw data and the Random Forest model, the system implements a ColumnTransformer with OneHotEncoder. This ensures that categorical strings (e.g., "divorced", "technician") are correctly mapped to numerical vectors without manual intervention.
3. Stateful Inference
The backend maintains a global state for the trained model and its associated preprocessor. This allows the user to train a model in one chat message and immediately run predictions against it in the next.
Installation and SetupPrerequisites

* Python 3.10+
* Ollama (with Mistral model installed)

## Environment Setup

   1. Clone the repository:
   
   git clone https://github.com
   cd agentic-ml-tools
   
   2. Install dependencies:
   
   pip install flask pandas scikit-learn ollama langchain-core langchain-ollama joblib
   
   3. Ensure Ollama is running locally:
   
   ollama serve
   
   
## Running the Application

   1. Start the Flask server:
   
   python app.py
   
   2. Access the interface at http://127.0.0.1:8000.

## Project Structure

├── app.py              # Flask backend and Agent logic
├── templates/
│   └── index.html      # Responsive chat interface
├── requirements.txt    # Project dependencies
└── data.csv            # Sample dataset for training (optional)

## Usage Example

   1. Training: Input "Train a model using banking_data.csv for the target column 'deposit'."
   2. Result: The system returns the training accuracy and confirms the model is ready.
   3. Inference: Input "Predict the outcome for a 45-year-old manager who is married."
   4. Agent Logic: The LLM extracts the features, calls the prediction tool, and formats the result into a natural language response.

License
Distributed under the MIT License. See LICENSE for more information.
------------------------------

