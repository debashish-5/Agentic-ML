from flask import Flask, render_template, jsonify, request
import pandas as pd
import os
import ollama
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Global variables to hold our trained objects
model = None
preprocessor = None

def train_ml_model(file_path: str, target_label: str) -> str:
    """Trains a model on a CSV file and updates global model/preprocessor."""
    global model, preprocessor
    
    if not os.path.exists(file_path):
        return "File not found"
    
    df = pd.read_csv(file_path)
    x = df.drop(target_label, axis=1)
    y = df[target_label]

    categorical_cols = x.select_dtypes(include=['object']).columns
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)],
        remainder='passthrough'
    )
    
    x_preprocessed = preprocessor.fit_transform(x)
    model = RandomForestClassifier()
    model.fit(x_preprocessed, y)
    
    accuracy = model.score(x_preprocessed, y)
    return f"Model trained successfully. Accuracy: {accuracy:.2f}"

def predict_value(input_data: dict):
    """Uses the global model and preprocessor to predict."""
    global model, preprocessor
    if model is None or preprocessor is None:
        return "Error: Model has not been trained yet. Please train the model first."
    
    x_new = pd.DataFrame([input_data])
    x_processed = preprocessor.transform(x_new)
    prediction = model.predict(x_processed)
    return {"Prediction": str(prediction[0])}

# Tools definition for Ollama
tools = [train_ml_model, predict_value]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/generate", methods=['POST'])
def answer():
    query = request.form.get('user_input')
    messages = [{'role': 'user', 'content': query}]
    
    # 1. Ask Mistral what to do
    response = ollama.chat(model="mistral", messages=messages, tools=tools)

    # 2. Check if Mistral wants to call a tool
    if response.message.tool_calls:
        for tool_call in response.message.tool_calls:
            # Map tool names to actual functions
            if tool_call.function.name == 'train_ml_model':
                result = train_ml_model(**tool_call.function.arguments)
            elif tool_call.function.name == 'predict_value':
                result = predict_value(tool_call.function.arguments)
            else:
                result = "Unknown tool"

            # 3. Feed the tool result back to Mistral for a friendly response
            messages.append(response.message)
            messages.append({'role': 'tool', 'content': str(result)})
            final_response = ollama.chat(model="mistral", messages=messages)
            return jsonify({"response": final_response.message.content})
    
    return jsonify({"response": response.message.content})

if __name__ == "__main__":
    # Ensure the templates folder exists
    if not os.path.exists('templates'):
        os.makedirs('templates')
    app.run(debug=True, port=8000)
