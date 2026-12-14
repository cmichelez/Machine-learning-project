
import dill
import gradio as gr
import pandas as pd


#Load the saved dataset and trained model
def load_resources(data_path, model_path):

    with open(data_path, "rb") as file:
        data = dill.load(file)

    x = data["X"]
    y = data["y"]

    with open(model_path, "rb") as file:
        model = dill.load(file)

    return {"X": x, "y": y, "model": model}


#Build the web interface
def build_webui(data_path, model_path):

    res = load_resources(data_path, model_path)

    #Retrieve passenger information and prediction
    def show_passenger(index):

        if index is None:
            return "", "", None, None, None

        index = int(index)

        row = res["X"].iloc[[index]]

        prediction = res["model"].predict(row)[0]

        gold = res["y"].iloc[index]

        #Satisfaction labels
        labels = {
            0: "Neutral / Dissatisfied",
            1: "Satisfied"
        }

        predicted_label = labels[prediction]
        actual_label = labels[gold]

        # Satisfaction pictures
        image_map = {
            0: "assets/sad.jpg",
            1: "assets/happy.jpg"
        }

        predicted_image = image_map[prediction]
        actual_image = image_map[gold]

        #Passenger features table
        features = pd.DataFrame({
            "Feature": row.columns,
            "Value": row.iloc[0].astype(str).values
        })

        #Returning all five outputs
        return (
            predicted_label,
            actual_label,
            features,
            predicted_image,
            actual_image
        )

    #Creating the Gradio interface
    with gr.Blocks(title="Airline Satisfaction") as demo:

        gr.Markdown("# Airline Satisfaction Prediction")

        gr.Markdown(
            "Select a passenger to compare predicted and actual satisfaction."
        )

        index = gr.Dropdown(
            choices=list(range(len(res["X"]))),
            value=0,
            label="Select passenger index"
        )

        with gr.Row():

            #Predicted satisfaction
            with gr.Column():

                pred = gr.Textbox(
                    label="Predicted Satisfaction",
                    interactive=False
                )

                pred_img = gr.Image(
                    label="Predicted Satisfaction Illustration",
                    interactive=False,
                    height=200
                )

            #Actual satisfaction
            with gr.Column():

                gold = gr.Textbox(
                    label="Actual Satisfaction",
                    interactive=False
                )

                gold_img = gr.Image(
                    label="Actual Satisfaction Illustration",
                    interactive=False,
                    height=200
                )

        #Passenger features
        gr.Markdown("## Passenger Features")

        table = gr.Dataframe(interactive=False)

        # Update when a different passenger is selected
        index.change(
            fn=show_passenger,
            inputs=index,
            outputs=[pred, gold, table, pred_img, gold_img]
        )

        #Displaying the first passenger when the website opens
        demo.load(
            fn=show_passenger,
            inputs=index,
            outputs=[pred, gold, table, pred_img, gold_img]
        )

    return demo


#Launching the web interface
def run_webui(
    data_path="test_data.pkl",
    model_path="model.pkl"
):
    build_webui(data_path, model_path).launch()

''' uv run airline webui '''