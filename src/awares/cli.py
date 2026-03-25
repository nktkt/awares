"""Command-line interface for AwaRes."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

console = Console()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@click.group()
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]))
def main(log_level: str) -> None:
    """AwaRes: Spatial-on-demand high-resolution crop retrieval for efficient VLMs."""
    setup_logging(log_level)


@main.command()
@click.option("--image", "-i", type=click.Path(exists=True), required=True, help="Input image path")
@click.option("--query", "-q", type=str, required=True, help="Visual question")
@click.option("--low-res", default=384, type=int, help="Low-resolution size")
@click.option("--high-res", default=768, type=int, help="High-resolution crop size")
def show_crops(image: str, query: str, low_res: int, high_res: int) -> None:
    """Visualize crop candidates for an image."""
    from PIL import Image as PILImage
    from awares.crops import CropCandidateSet, CropExtractor

    img = PILImage.open(image)
    crop_set = CropCandidateSet()
    extractor = CropExtractor(
        low_res_size=(low_res, low_res),
        high_res_size=(high_res, high_res),
        crop_set=crop_set,
    )

    console.print(f"[bold]Image: {image} ({img.width}x{img.height})[/bold]")
    console.print(f"[bold]Question: {query}[/bold]\n")

    table = Table(title="Crop Candidates")
    table.add_column("Name", style="bold")
    table.add_column("Region (x1,y1,x2,y2)")
    table.add_column("Pixels (l,t,r,b)")
    table.add_column("Area %", justify="right")

    for crop in crop_set.candidates:
        box = crop.to_pixel_box(img.width, img.height)
        table.add_row(
            crop.name,
            f"({crop.x1:.2f}, {crop.y1:.2f}, {crop.x2:.2f}, {crop.y2:.2f})",
            f"({box[0]}, {box[1]}, {box[2]}, {box[3]})",
            f"{crop.area * 100:.0f}%",
        )

    console.print(table)

    low_res_img = extractor.create_low_res(img)
    console.print(f"\n[green]Low-res: {low_res_img.size[0]}x{low_res_img.size[1]}[/green]")


@main.command()
@click.option("--qa-file", "-q", type=click.Path(exists=True), required=True, help="QA pairs JSONL")
@click.option("--output", "-o", default="data/curated/trajectories.jsonl", help="Output path")
@click.option("--iou-threshold", default=0.5, type=float, help="IoU threshold for crop selection")
def curate_data(qa_file: str, output: str, iou_threshold: float) -> None:
    """Build training trajectories from QA pairs."""
    from awares.crops import CropSelector, CropCandidateSet
    from awares.data import TrajectoryBuilder, ResolutionLabel

    crop_set = CropCandidateSet()
    selector = CropSelector(crop_set, iou_threshold=iou_threshold)
    builder = TrajectoryBuilder(crop_set)

    trajectories = []
    with open(qa_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            question = data.get("question", "")
            answer = data.get("answer", "")
            label = data.get("label", "LR")
            bbox = data.get("bbox")

            if label == "HR" and bbox:
                crop_names = selector.select_names_from_box(tuple(bbox))
                traj = builder.build_hr_trajectory(question, answer, crop_names)
            else:
                traj = builder.build_lr_trajectory(question, answer)
            trajectories.append(traj)

    count = builder.save_trajectories(trajectories, Path(output))
    console.print(f"[green]Saved {count} trajectories to {output}[/green]")

    lr = sum(1 for t in trajectories if t.label == ResolutionLabel.LR)
    hr = sum(1 for t in trajectories if t.label == ResolutionLabel.HR)
    console.print(f"  LR (direct answer): {lr}")
    console.print(f"  HR (tool-call): {hr}")


@main.command()
@click.option("--trajectories", "-t", type=click.Path(exists=True), required=True, help="Trajectories JSONL")
@click.option("--output-dir", "-o", default="checkpoints/sft", help="Model output directory")
@click.option("--lr", default=4e-5, type=float, help="Learning rate")
@click.option("--epochs", default=3, type=int, help="Number of epochs")
@click.option("--tool-weight", default=2.0, type=float, help="Weight for tool-call tokens")
def train_sft(
    trajectories: str, output_dir: str, lr: float, epochs: int, tool_weight: float
) -> None:
    """Run cold-start SFT training."""
    from awares.config import SFTConfig
    from awares.data import TrajectoryBuilder
    from awares.training import SFTTrainer

    config = SFTConfig(
        learning_rate=lr,
        num_epochs=epochs,
        tool_call_weight=tool_weight,
        output_dir=Path(output_dir),
    )

    builder = TrajectoryBuilder()
    trajs = builder.load_trajectories(Path(trajectories))
    console.print(f"[bold]Loaded {len(trajs)} trajectories[/bold]")

    trainer = SFTTrainer(config)
    metrics = trainer.train(trajs)

    table = Table(title="SFT Training Results")
    for k, v in metrics.summary().items():
        table.add_column(k)
    table.add_row(*[str(v) for v in metrics.summary().values()])
    console.print(table)


@main.command()
@click.option("--trajectories", "-t", type=click.Path(exists=True), required=True, help="Trajectories JSONL")
@click.option("--output-dir", "-o", default="checkpoints/grpo", help="Model output directory")
@click.option("--group-size", default=8, type=int, help="Rollout group size G")
@click.option("--alpha-miss", default=0.3, type=float, help="Missed crop penalty")
@click.option("--alpha-use", default=0.05, type=float, help="Tool use base penalty")
@click.option("--lambda-cost", default=0.1, type=float, help="Per-crop area cost")
def train_grpo(
    trajectories: str,
    output_dir: str,
    group_size: int,
    alpha_miss: float,
    alpha_use: float,
    lambda_cost: float,
) -> None:
    """Run GRPO training."""
    from awares.config import GRPOConfig
    from awares.data import TrajectoryBuilder
    from awares.training import GRPOTrainer

    config = GRPOConfig(
        group_size=group_size,
        alpha_miss=alpha_miss,
        alpha_use=alpha_use,
        lambda_cost=lambda_cost,
        output_dir=Path(output_dir),
    )

    builder = TrajectoryBuilder()
    trajs = builder.load_trajectories(Path(trajectories))
    prompts = [
        {"question": t.question, "answer": t.answer, "label": t.label.value}
        for t in trajs
    ]
    console.print(f"[bold]Loaded {len(prompts)} prompts for GRPO[/bold]")

    trainer = GRPOTrainer(config)
    metrics = trainer.train(prompts)

    table = Table(title="GRPO Training Results")
    for k, v in metrics.summary().items():
        table.add_column(k)
    table.add_row(*[f"{v:.4f}" if isinstance(v, float) else str(v) for v in metrics.summary().values()])
    console.print(table)


@main.command()
@click.option("--image", "-i", type=click.Path(exists=True), required=True, help="Input image")
@click.option("--question", "-q", type=str, required=True, help="Visual question")
def infer(image: str, question: str) -> None:
    """Run inference on a single image."""
    from PIL import Image as PILImage
    from awares.inference import AwaResPipeline

    img = PILImage.open(image)
    pipeline = AwaResPipeline()
    result = pipeline.run(img, question)

    console.print(f"\n[bold]Question:[/bold] {result.question}")
    console.print(f"[bold]Answer:[/bold] {result.answer}")
    console.print(f"[bold]Used tool:[/bold] {result.used_tool}")
    if result.crop_names:
        console.print(f"[bold]Crops:[/bold] {', '.join(result.crop_names)}")
    console.print(f"[bold]Visual tokens:[/bold] {result.num_visual_tokens}")
    console.print(f"[bold]Turns:[/bold] {result.num_turns}")


@main.command()
def init_config() -> None:
    """Generate a default configuration file."""
    from awares.config import AwaResConfig

    config = AwaResConfig()
    path = Path("awares_config.json")
    config.save(path)
    console.print(f"[green]Config saved to {path}[/green]")


if __name__ == "__main__":
    main()
