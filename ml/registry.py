"""Echanges avec MLflow : experiences, registre des versions et modele en service."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import mlflow
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from ml.evaluate import evaluate
from ml.promotion import decide

NAME = "visioparc"
PRODUCTION = "production"


def download(client: MlflowClient, version: str | None, output: Path) -> str | None:
    """Telecharge une version (ou celle en service). None si aucun modele n'est en service."""
    try:
        found = (
            client.get_model_version(NAME, version.lstrip("v"))
            if version
            else client.get_model_version_by_alias(NAME, PRODUCTION)
        )
    except MlflowException as error:
        if version is None and error.error_code in {
            "RESOURCE_DOES_NOT_EXIST",
            "INVALID_PARAMETER_VALUE",
        }:
            return None
        raise
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    folder = Path(client.download_artifacts(found.run_id, "model", str(output)))
    for item in folder.iterdir():
        shutil.move(item, output / item.name)
    folder.rmdir()
    return f"v{found.version}"


def submit(candidate: Path, dataset: Path, rule_path: Path, workdir: Path) -> dict:
    """Journalise le candidat, applique la regle et cree une version s'il est promu."""
    client = MlflowClient()
    metadata = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
    rule = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
    current = download(client, None, workdir / "production")
    reference = None
    if current:
        # Le modele en service est remesure sur les donnees de validation actuelles.
        reference = evaluate(workdir / "production", dataset, "val")
    decision = decide(metadata["validation_metrics"], reference, rule)

    mlflow.set_experiment(NAME)
    label = f"{metadata['dataset_version']}-{metadata['config']}"
    with mlflow.start_run(run_name=label) as active:
        run_id = active.info.run_id
        mlflow.log_params(
            {
                "architecture": metadata["architecture"],
                "config": metadata["config"],
                "dataset_version": metadata["dataset_version"],
                **metadata["params"],
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in metadata["metrics"].items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in metadata["validation_metrics"].items()})
        if reference:
            mlflow.log_metric("production_val_f1_macro", reference["f1_macro"])
        mlflow.log_metric("training_seconds", metadata["training_seconds"])
        mlflow.set_tags(
            {
                "git_commit": metadata["git_commit"],
                "dvc_hash": metadata["dvc_hash"],
                "promotion": "acceptee" if decision.promoted else "refusee",
                "promotion_reasons": " ; ".join(decision.reasons),
            }
        )
        metadata["mlflow_run_id"] = run_id
        if decision.promoted:
            try:
                client.create_registered_model(NAME)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
            version = client.create_model_version(NAME, f"{active.info.artifact_uri}/model", run_id=run_id)
            metadata["model_version"] = f"v{version.version}"
        (candidate / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(candidate), "model")
    return {
        "promoted": decision.promoted,
        "version": metadata["model_version"] if decision.promoted else "",
        "previous": current or "aucune",
        "reasons": decision.reasons,
        "run_id": run_id,
    }


def set_production(version: str) -> None:
    MlflowClient().set_registered_model_alias(NAME, PRODUCTION, version.lstrip("v"))


def publish_outputs(result: dict) -> None:
    """Rend le resultat disponible aux jobs suivants de GitHub Actions."""
    if target := os.environ.get("GITHUB_OUTPUT"):
        with open(target, "a", encoding="utf-8") as stream:
            stream.write(f"promoted={str(result['promoted']).lower()}\n")
            stream.write(f"version={result['version']}\n")
    if target := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(target, "a", encoding="utf-8") as stream:
            title = f"Promu : {result['version']}" if result["promoted"] else "Candidat refuse"
            stream.write(f"### {title}\n\n- Modele precedent : {result['previous']}\n")
            stream.write(f"- Run MLflow : `{result['run_id']}`\n")
            stream.writelines(f"- {reason}\n" for reason in result["reasons"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    push = commands.add_parser("submit")
    push.add_argument("--candidate", type=Path, default=Path("artifacts/candidate"))
    push.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    push.add_argument("--rule", type=Path, default=Path("configs/promotion.yaml"))
    push.add_argument("--workdir", type=Path, default=Path("artifacts"))
    pull = commands.add_parser("download")
    pull.add_argument("--version", default="", help="ex. v2 ; vide = version en service")
    pull.add_argument("--output", type=Path, default=Path("model"))
    alias = commands.add_parser("set-production")
    alias.add_argument("version")
    args = parser.parse_args()
    if args.command == "submit":
        result = submit(args.candidate, args.dataset, args.rule, args.workdir)
        publish_outputs(result)
        print(json.dumps(result, indent=2))
    elif args.command == "download":
        version = download(MlflowClient(), args.version or None, args.output)
        if version is None:
            raise SystemExit("Aucun modele en service dans MLflow. Lancez d'abord un entrainement.")
        print(version)
    else:
        set_production(args.version)
        print(f"{args.version} est maintenant la version en service.")


if __name__ == "__main__":
    main()
