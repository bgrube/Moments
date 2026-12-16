#!/usr/bin/env python3

"""Performs input-output test for moment calculation for unpolarized
photoproduction using JPAC moments and GlueX high-energy data"""


from __future__ import annotations

import functools
import numpy as np

from moments.ComplexRepresentationUtilities import (
  compositeCovMatrixFromMinimalCov,
  minimalCovMatricesFromAugmentedCov,
)
from moments.MomentCalculator import (
  MomentResultsKinematicBinning,
  QnMomentIndex,
)
from workflow.PlottingUtilities import (
  plotComplexMatrix,
  plotRealMatrix,
)
from workflow import Utilities


# always flush print() to reduce garbling of log files due to buffering
print = functools.partial(print, flush = True)


if __name__ == "__main__":
  timer = Utilities.Timer()
  timer.start("Total time for analysis")
  Utilities.printGitInfo()

  # plot augmented covariance matrix
  momentResultsPath = "./plots/PiPiPol/2017_01_ver05/tbin_0.100_0.114/PARA_0.maxL_4/unnorm_moments_phys.pkl"
  momentResults = MomentResultsKinematicBinning.loadPickle(momentResultsPath)
  momentResult = momentResults[3]  # pi+pi- mass bin at 0.74 GeV
  print(f"{momentResult=}")
  Vunnorm_aug = momentResult.augmentedCovarianceMatrix
  H000val = momentResult[momentResult.indices[QnMomentIndex(momentIndex = 0, L = 0, M = 0)]].val  # get value of H_0(0, 0)
  Vscaled_aug = Vunnorm_aug / H000val**2
  momentResult.normalize()
  Vnorm_aug = momentResult.augmentedCovarianceMatrix
  Vdiff_aug = Vnorm_aug - Vscaled_aug
  for label, V_aug, zRangeAbs, zRangeImag, zRangeComp in (
    ("Unnormalized", Vunnorm_aug, 0.5e8, 1.2e6,  0.5e7),
    ("Scaled",       Vscaled_aug,  7e-4, 3.2e-6, 5e-6),
    ("Normalized",   Vnorm_aug,    7e-4, 3.2e-6, 5e-6),
    ("Difference",   Vdiff_aug,    7e-4, 3.2e-6, 5e-6),
  ):
    V_comp = compositeCovMatrixFromMinimalCov(*minimalCovMatricesFromAugmentedCov(V_aug))
    print("-------------------------------------------------------------------------------")
    print(f"{label} augmented covariance matrix:\n{V_aug}")
    print(f"{label} augmented covariance matrix (diagonal):\n{np.diag(V_aug)}")
    plotComplexMatrix(
      complexMatrix     = V_aug,
      pdfFileNamePrefix = f"./V_{label}_",
      axisTitles        = ("Index", "Index"),
      plotTitle         = "",
      # zRangeAbs         = None,
      # zRangeImag        = None,
      zRangeAbs         = zRangeAbs,
      zRangeImag        = zRangeImag,
    )
    print(f"{label} composite covariance matrix:\n{V_comp}")
    print(f"{label} composite covariance matrix (diagonal):\n{np.diag(V_comp)}")
    plotRealMatrix(
      matrix      = V_comp,
      pdfFilePath = f"./V_{label}_comp.pdf",
      axisTitles  = ("Index", "Index"),
      plotTitle   = "",
      # zRange      = (None, None),
      zRange      = (-zRangeComp, +zRangeComp),
      cmap        = "RdBu",
    )

  timer.stop("Total time for analysis")
  print(timer.summary)
