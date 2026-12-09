import dill
import gradio as gr
import pandas as pd

def load_resources(data_path, model_path):
    with open(data_path, "rb") as file:
        data = dill.load(file)

    x = data["X"]
    y = data["y"]

    with open(model_path, "rb") as file:
        model = dill.load(file)

    return {"X": x, "y": y, "model": model}


def build_webui(data_path, model_path):

    res = load_resources(data_path, model_path)

    def show_passenger(index):

        index = int(index)

        row = res["X"].iloc[[index]]

        prediction = res["model"].predict(row)[0]

        gold = res["y"].iloc[index]

        labels = {
            0: "Neutral / Dissatisfied",
            1: "Satisfied"
        }

        predicted_label = labels[prediction]
        actual_label = labels[gold]

        features = pd.DataFrame({
            "Feature": row.columns,
            "Value": row.iloc[0].astype(str).values
        })

        return predicted_label, actual_label, features

    with gr.Blocks(title="Airline Satisfaction") as demo:

        gr.Markdown("# Airline Satisfaction Prediction")

        gr.Markdown("Select a passenger to compare predicted and actual satisfaction.")

        index = gr.Dropdown(
            choices=list(range(len(res["X"]))),
            value=0,
            label="Select passenger index"
        )

        with gr.Row():
            pred = gr.Textbox(
                label="Predicted Satisfaction",
                interactive=False
            )

            gold = gr.Textbox(
                label="Actual Satisfaction",
                interactive=False
            )

        gr.Markdown("## Passenger Features")

        table = gr.Dataframe(interactive=False)

        index.change(
            fn=show_passenger,
            inputs=index,
            outputs=[pred, gold, table]
        )

        demo.load(
            fn=show_passenger,
            inputs=index,
            outputs=[pred, gold, table]
        )

    return demo

    def show_passenger(index):

        index = int(index)

        row = res["X"].iloc[[index]]

        prediction = res["model"].predict(row)[0]

        gold = res["y"].iloc[index]

        labels = {
            0: "Neutral / Dissatisfied",
            1: "Satisfied"
        }

        predicted_label = labels[prediction]
        actual_label = labels[gold]

        features = pd.DataFrame({
            "Feature": row.columns,
            "Value": row.iloc[0].astype(str).values
        })

        return predicted_label, actual_label, features


def run_webui(
    data_path="test_data.pkl",
    model_path="model.pkl"
):
    build_webui(data_path, model_path).launch()