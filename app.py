# gradio app for Water Potability

import gradio as gr
import pandas as pd
import pickle

with open("water_potability.pkl", "rb") as f:
    model = pickle.load(f)

def predict_potability(ph,Hardness,Solids,Chloramines,Sulfate,Conductivity,Organic_carbon,Trihalomethanes,Turbidity):
  
    input_df = pd.DataFrame([[
        ph,
        Hardness,
        Solids,
        Chloramines,
        Sulfate,
        Conductivity,
        Organic_carbon,
        Trihalomethanes,
        Turbidity
    ]], columns=[
        'ph',
        'Hardness',
        'Solids',
        'Chloramines',
        'Sulfate',
        'Conductivity',
        'Organic_carbon',
        'Trihalomethanes',
        'Turbidity'
    ])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        return "Water is Potable"
    else:
        return "Water is Not Potable"


inputs = [
    gr.Number(label="pH", value=7.0),
    gr.Number(label="Hardness", value=200),
    gr.Number(label="Solids", value=20000),
    gr.Number(label="Chloramines", value=7),
    gr.Number(label="Sulfate", value=330),
    gr.Number(label="Conductivity", value=400),
    gr.Number(label="Organic Carbon", value=14),
    gr.Number(label="Trihalomethanes", value=80),
    gr.Number(label="Turbidity", value=4)
]

app = gr.Interface(
    fn=predict_potability,
    inputs=inputs,
    outputs="text",
    title="Water Potability Predictor",
)

app.launch(share=True)
