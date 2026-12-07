#!/usr/bin/env python3

"""Performs input-output test for moment calculation for unpolarized
photoproduction using JPAC moments and GlueX high-energy data"""


from __future__ import annotations

from copy import deepcopy
import functools
import sys

import ROOT

from scripts.plotWeightedMc import plotWeightedMc
ROOT.PyConfig.DisableRootLogon = True  # prevent loading of `~/.rootlogon.C`

from moments.MomentCalculator import MomentResult
from scripts.calculateMoments import calculateMoments
from scripts.plotIntensityFunctions import plotIntensityFunctions
from scripts.plotMoments import (
  plotMoments,
  readMomentResultsJpac,
)
from scripts.weightDataWithMoments import weightDataWithMoments
from workflow.AnalysisConfig import (
  AnalysisConfig,
  CFG_POLARIZED_PIPI,
  MomentIndices,
)
from workflow.DataWeightingUtilities import CPP_CODE_RDF_RANDOM_NMB_GENERATOR
from workflow.PlottingUtilities import (
  HistAxisBinning,
  KinematicBinningVariable,
  setupPlotStyle,
)
from workflow.RootUtilities import loadBasisFunctionsLibrary
from workflow import Utilities


# always flush print() to reduce garbling of log files due to buffering
print = functools.partial(print, flush = True)


if __name__ == "__main__":
  timer = Utilities.Timer()
  timer.start("Total time for analysis")
  Utilities.printGitInfo()
  ROOT.gROOT.SetBatch(True)
  loadBasisFunctionsLibrary()  # initializes OpenMP and loads `cpp/basisFunctions.C`
  setupPlotStyle()

  # declare C++ functions
  ROOT.gInterpreter.Declare(CPP_CODE_RDF_RANDOM_NMB_GENERATOR)

  cfg = deepcopy(CFG_POLARIZED_PIPI)  # perform analysis of polarized gamma p -> (pi+ pi-) p data
  cfg.dataPeriods   = ("2017_01_ver05", )
  cfg.tBinLabels    = ("tbin_0.100_0.114", )
  cfg.beamPolLabels = ("UNPOL", )
  cfg.massBinning   = HistAxisBinning(
    nmbBins = 7,     # 40 MeV wide bins in mass range of SDME analysis; for 2017_01_ver05 data
    minVal  = 0.60,  # [GeV]
    maxVal  = 0.88,  # [GeV]
    _var    = KinematicBinningVariable(
      name      = "mass",
      label     = "#it{m}_{#it{#pi}^{#plus}#it{#pi}^{#minus}}",
      unit      = "GeV/#it{c}^{2}",
      nmbDigits = 3,
    ),
  )

  # redirect weighted data
  def convertedFilePathPiPiPol(
    cfg:          AnalysisConfig,
    dataType:     AnalysisConfig.DataType,
    dataPeriod:   str,
    tBinLabel:    str,
    beamPolLabel: str,  #!NOTE! not used; always use PARA_0
  ) -> str | None:
    """Returns path of data file in converted format based on data type, data period, t bin label, and beam polarization label"""
    convertedDataDirBasePath = f"./data/PiPi/polarized/{dataPeriod}/{tBinLabel}/{cfg.subsystem.pairLabel}"
    # one input file for each data type
    if dataType == AnalysisConfig.DataType.REAL_DATA:
      return f"{convertedDataDirBasePath}/data_flat_PARA_0.root"
    elif dataType == AnalysisConfig.DataType.ACCEPTED_PHASE_SPACE:
      return f"{convertedDataDirBasePath}/phaseSpace_acc_flat_PARA_0.root"
    elif dataType == AnalysisConfig.DataType.GENERATED_PHASE_SPACE:
      return f"{convertedDataDirBasePath}/phaseSpace_gen_flat_PARA_0.root"
    else:
      raise ValueError(f"Unknown data type: {dataType}")
  cfg._convertedFilePath = convertedFilePathPiPiPol
  cfg.dataDirBasePath = "./data/PiPi/test"

  print("\n=== MC input-output study with GlueX acceptance =======================")
  # loop over L_max values that are used to generate weighted MC
  for maxL in (4, 6):  # true L_max used to generate MC data
    cfgGen = deepcopy(cfg)
    cfgGen.maxLs = (maxL, )
    cfgGen.outFileDirBasePath = f"./plots/test/PiPiPol.trueMaxL_{maxL}"
    # load JPAC moment values
    massBinningJpac = HistAxisBinning(  # JPAC binning
      nmbBins = 100,  # 10 MeV wide bins
      minVal  = 0.4,  # [GeV]
      maxVal  = 1.4,  # [GeV]
    )
    jpacMoments = readMomentResultsJpac(
      momentIndices = MomentIndices(maxL),
      binVarMass    = cfg.massBinning.var,
      tBinLabel     = "t=0.40-0.50",
      dataDirPath   = "./data/PiPi/unpolarized/2406.08016/ylm_high",
      nmbQnDigits   = 2,
    )
    # select mass bins from JPAC moments that are closest to chosen binning
    massBinIndicesJpac = tuple(massBinningJpac.findBin(mass + sys.float_info.epsilon) for mass in cfg.massBinning)
    print(f"Generating data using JPAC moment values for mass bins {[(index, massBinningJpac[index]) for index in massBinIndicesJpac]}")
    jpacMoments.moments[:] = [jpacMoments[index] for index in massBinIndicesJpac]
    jpacMomentsFileName = f"testMomentsPhotoProdJpac.maxL_{maxL}.pkl"
    jpacMomentsDir = f"{cfgGen.outFileDirPath(cfg.dataPeriods[0], cfg.tBinLabels[0], cfg.beamPolLabels[0], maxL)}"
    Utilities.makeDirPath(jpacMomentsDir)
    jpacMomentsUnnormFilePath = f"{jpacMomentsDir}/{cfg.outFileNamePrefix}_{jpacMomentsFileName}"
    jpacMoments.savePickle(jpacMomentsUnnormFilePath)
    # weight accepted phase-space data with JPAC moments in converted format
    massBinningForWeighting = deepcopy(cfg.massBinning)
    #TODO Using the approach below we cannot reweight the mass
    #  distribution correctly because we only know the true generated
    #  mass distribution from JPAC's H(0, 0) but would need to know
    #  the true accepted one.  We hence can only compare normalized
    #  moments.  An alternative approach would be to first generate
    #  events according to the JPAC moments using th thrown
    #  phase-space MC and then apply the acceptance weighting.
    weightDataWithMoments(
      cfg                       = cfgGen,
      momentsFileName           = jpacMomentsFileName,
      dataType                  = AnalysisConfig.DataType.ACCEPTED_PHASE_SPACE,
      useIntensityTerms         = MomentResult.IntensityTermsType.PARITY_CONSERVING,
      weightInputData           = False,
      massBinningForWeighting   = massBinningForWeighting,
      reweightMassDistribution  = False,
      weightedDataDirPathSuffix = "_Jpac",
    )
    # calculate moments from weighted MC
    cfgAna = deepcopy(cfg)
    cfgAna.normalizeMoments = True
    def convertedFilePathGen(
      cfg:          AnalysisConfig,
      dataType:     AnalysisConfig.DataType,
      dataPeriod:   str,
      tBinLabel:    str,
      beamPolLabel: str
    ) -> str | None:
      """Returns path of data file in converted format based on data type, data period, t bin label, and beam polarization label"""
      # one input file for each data type
      convertedDataDirBasePath = f"./data/PiPi/polarized/{dataPeriod}/{tBinLabel}/{cfg.subsystem.pairLabel}"
      if dataType == AnalysisConfig.DataType.REAL_DATA:
        return f"{cfg.convertedDataDirBasePath(dataPeriod, tBinLabel)}/weightedMc.maxL_{maxL}_Jpac/{beamPolLabel}/weighted_mc_ACCEPTED_PHASE_SPACE_parityConserving_flat.root"
      elif dataType == AnalysisConfig.DataType.ACCEPTED_PHASE_SPACE:
        return f"{convertedDataDirBasePath}/phaseSpace_acc_flat_PARA_0.root"
      elif dataType == AnalysisConfig.DataType.GENERATED_PHASE_SPACE:
        return f"{convertedDataDirBasePath}/phaseSpace_gen_flat_PARA_0.root"
      else:
        raise ValueError(f"Unknown data type: {dataType}")
    cfgAna._convertedFilePath = convertedFilePathGen
    cfgAna.outFileDirBasePath = cfgGen.outFileDirBasePath
    cfgAna.maxLs = (  # L_max values used to analyze the weighted MC
      4,
      # (4, 6),
      # (4, 8),
      # (4, 12),
      # (4, 24),
      # (4, 32),
      6,
      # (6, 8),
      # (6, 12),
      # (6, 24),
      # (6, 32),
      # (8, 12),
      # (8, 24),
      # (8, 32),
    )
    calculateMoments(
      cfg                            = cfgAna,
      additionalColumnDefs           = {},
      additionalCuts                 = (),
      forceIntegralMatrixCalculation = True,
    )
    # plot moments from weighted MC
    cfgAna.plotMomentsInBins = True
    jpacMoments.normalize()  # normalized JPAC moments for plotting
    jpacMomentsNormFilePath = f"{jpacMomentsDir}/norm_{jpacMomentsFileName}"
    jpacMoments.savePickle(jpacMomentsNormFilePath)
    plotMoments(
      cfg                         = cfgAna,
      scaleFactorPhysicalMoments  = 1.0,  # no scaling
      compareTo                   = (jpacMomentsNormFilePath, "True Values"),
      normalizeComparisonMoments  = False,  # scale comparison moments to estimated moments
      outFileType                 = "pdf",
      # outFileType                 = "root",
      yAxisUnit                   = "",
    )
    # plot intensity functions and make them positive definite
    plotIntensityFunctions(
      cfg                      = cfgAna,
      momentType               = "phys",
      # makeIntensityPosDefinite = True,  # this is expensive
      makeIntensityPosDefinite = False,
      overrideBeamPolInfo      = None,
    )

  timer.stop("Total time for analysis")
  print(timer.summary)
