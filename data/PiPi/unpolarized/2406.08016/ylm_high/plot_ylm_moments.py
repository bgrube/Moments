#!/usr/bin/env python3
"""Overlay Y_LM moments for each L as a function of pi+pi- mass.

The script expects data files in the same directory, named like
  Y<2-digit L><2-digit M>t=0.40-0.50.dat

The first line of each file is treated as a header and ignored. The
remaining lines must contain whitespace-separated columns:
  mass_GeV  moment  uncertainty

For each L = 0, ..., 16, the script writes one plot containing all
available M = 0, ..., L moments. Each moment is drawn as a line with a
shaded one-standard-deviation uncertainty band.
"""

from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
  parser = argparse.ArgumentParser(description="Plot Y_LM moments grouped by L.")
  parser.add_argument(
    "--t-bin",
    default="0.40-0.50",
    help="t-bin string used in filenames (default: 0.40-0.50)",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=None,
    help="Directory for plots (default: same directory as this script)",
  )
  parser.add_argument(
    "--format",
    choices=("png", "pdf", "svg"),
    default="pdf",
    help="Plot format (default: pdf)",
  )
  return parser.parse_args()


def load_moment_file(path):
  # The first row contains un-commented column names.
  data = np.loadtxt(path, comments="#", skiprows=1, ndmin=2)
  if data.shape[1] < 3:
    raise ValueError(
      f"{path.name}: expected at least 3 columns, found {data.shape[1]}"
    )

  mass = data[:, 0]
  moment = data[:, 1]
  uncertainty = data[:, 2]

  order = np.argsort(mass)
  return mass[order], moment[order], uncertainty[order]


def main():
  args = parse_args()
  data_dir = Path(__file__).resolve().parent
  output_dir = args.output_dir or data_dir
  output_dir.mkdir(parents=True, exist_ok=True)

  for L in range(17):
    fig, ax = plt.subplots(figsize=(9, 6))
    files_plotted = 0

    for M in range(L + 1):
      filename = f"Y{L:02d}{M:02d}t={args.t_bin}.dat"
      path = data_dir / filename

      if not path.is_file():
        print(f"Warning: skipping missing file {filename}")
        continue

      try:
        mass, moment, uncertainty = load_moment_file(path)
      except (OSError, ValueError) as exc:
        print(f"Warning: skipping {filename}: {exc}")
        continue

      # Draw the central values as a line and use the same color for
      # the corresponding shaded uncertainty band.
      line, = ax.plot(
        mass,
        moment,
        linewidth=1.5,
        label=rf"$M = {M}$",
      )
      ax.fill_between(
        mass,
        moment - uncertainty,
        moment + uncertainty,
        color=line.get_color(),
        alpha=0.20,
        linewidth=0,
      )
      files_plotted += 1

    if files_plotted == 0:
      plt.close(fig)
      print(f"No data found for L={L}; no plot created.")
      continue

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"$m(\pi^+\pi^-)$ [GeV]")
    ax.set_ylabel(rf"$H({L}, M)$ [$\mu$b / GeV$^3$]")
    ax.set_title(rf"JPAC spherical-harmonic moments for $L = {L}$, $t = {args.t_bin}$ GeV$^2$")
    ax.grid(True, alpha=0.25)
    ax.legend(
      title=rf"$L = {L}$",
      ncol=max(1, min(4, (files_plotted + 3) // 4)),
    )
    fig.tight_layout()

    output_path = output_dir / f"Y_L{L:02d}_t={args.t_bin}.{args.format}"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
  main()
