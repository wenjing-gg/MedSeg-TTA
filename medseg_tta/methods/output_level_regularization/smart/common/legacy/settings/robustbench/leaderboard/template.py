import json
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Union

from jinja2 import Environment, PackageLoader, select_autoescape

from robustbench.model_zoo.enums import BenchmarkDataset, ThreatModel
from robustbench.utils import ACC_FIELDS


def generate_leaderboard(dataset: Union[str, BenchmarkDataset],
                         threat_model: Union[str, ThreatModel],
                         models_folder: str = None) -> str:
    dataset_: BenchmarkDataset = BenchmarkDataset(dataset)
    threat_model_: ThreatModel = ThreatModel(threat_model)

    folder = Path(models_folder or os.environ["MEDSEG_OUTPUT_DIR"]) / dataset_.value / threat_model_.value

    acc_field = ACC_FIELDS[threat_model_]

    models = []
    for model_path in folder.glob("*.json"):
        with open(model_path) as fp:
            model = json.load(fp)

        models.append(model)

    models.sort(key=lambda x: x[acc_field], reverse=True)

    env = Environment(loader=PackageLoader('robustbench', 'leaderboard'),
                      autoescape=select_autoescape(['html', 'xml']))

    template = env.get_template('leaderboard.html.j2')

    result = template.render(threat_model=threat_model, dataset=dataset, models=models, acc_field=acc_field)
    print(result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        help="The dataset of the desired leaderboard."
    )
    parser.add_argument(
        "--threat_model",
        type=str,
        help="The threat model of the desired leaderboard."
    )
    parser.add_argument(
        "--models_folder",
        type=str,
        default=os.getenv("MEDSEG_OUTPUT_DIR"),
        help="The base folder of the model JSON files"
    )
    args = parser.parse_args()

    generate_leaderboard(args.dataset, args.threat_model, args.models_folder)
