
from flask import Flask, render_template,jsonify,request
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
import os
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
import ollama
model = ChatOllama(model="mistral")
parser = StrOutputParser()
import joblib
#lets create train model function
def train_ml_model(file_path: str, target_label: str) -> str:
    """
    Trains Decisiontreeclassifier model on a csv file and returns the accuracy.
    Args:
    file_path: path to the csv file
    target_label: the column name to be predict
    """
    if not os.path.exists(file_path):
        return "File not found"
    #load data 
    df = pd.read_csv(file_path)
    x = df.drop(target_label,axis=1)
    y = df[target_label]
    ## okay lets preprocessing (onehotencoding for categorical features)
    #note: in case of production use columntransformer for better handling 
    #x_encoded = pd.get_dummies(x)
    #no we use Columntransformer
    #taking only categoircal columns name 
    categoroical_cols = x.select_dtypes(include=['object']).columns
    #initalizing the ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[('cat',OneHotEncoder( handle_unknown='ignore'),categoroical_cols )],
        remainder='passthrough'
    )
    x_preprocessed = preprocessor.fit_transform(x)

    #train model
    model = RandomForestClassifier()
    model.fit(x_preprocessed,y)
    #evalutes 
    accuracy  = model.score(x_preprocessed,y)
    # #save 
    # joblib.dump(model,"my_model.pkl")
    return model ,preprocessor ,f"Model trained successfully. Accuracy: {accuracy:.2f}"

#2nd creating function for predict data
def predict_value(input_data:dict,model_path:str="my_model.pkl"):
    x_new = pd.DataFrame([input_data])
    x_precessed = preprocessor.transform(x_new)
    predicion = model.predict(x_precessed)
    return {"Prediction":predicion[0]}

tools = [train_ml_model,predict_value]

# #user want prediction
# messages = [{'role': 'user', 'content': 'Predict the outcome for a 32-year-old divorced customer using my_model.pkl'}]
# response = ollama.chat(
#     model = "mistral",
#     messages=messages,
#     tools=tools,

# )
# #handle the tool call
# for tool in response.message.tool_calls or []:
#     if tool.function.name == 'predict_value':
#     # The LLM extracts arguments like {'age': 32, 'status': 'divorced'} from the prompt
#         result = predict_value(**tool.function.arguments)
#         messages.append(response.message)
#         messages.append({'role':'tool','content':str(result)})
#         final_response = ollama.chat(model="mistral",messages=messages)
#         print(final_response.message.content)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/generate", methods=['POST'])  # Fixed 'method' to 'methods'
def answer():
    query = request.form.get('user_input')
    
    # Send user query to Ollama with tools
    messages = [{'role': 'user', 'content': query}]
    response = ollama.chat(model="mistral", messages=messages, tools=tools)

    # If the model wants to use a tool (like predict_value)
    if response.message.tool_calls:
        for tool_call in response.message.tool_calls:
            if tool_call.function.name == 'predict_value':
                # Execute tool
                result = predict_value(**tool_call.function.arguments)
                
                # Feed result back to LLM for a natural language summary
                messages.append(response.message)
                messages.append({'role': 'tool', 'content': str(result)})
                final_response = ollama.chat(model="mistral", messages=messages)
                return jsonify({"response": final_response.message.content})
    
    # If no tool was called, just return the direct message
    return jsonify({"response": response.message.content})








if __name__ == "__main__":
    app.run(debug=True,port=8000)