from fire import Fire

from Airline.webui import run_webui


def main():
    Fire({"webui": run_webui})
