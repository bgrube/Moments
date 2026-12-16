"""
Module that provides functions to convert between different
representations of complex-valued vectors and their associated
covariance matrix

Three representations are supported:

i) Minimal real-valued representation: An n-dimensional complex vector
   x is represented by two n-dimensional real vectors x_real and
   x_imag representing its real and imaginary parts. The associated
   covariance matrix is represented by three real n x n matrices
   V_real_real, V_real_imag, and V_imag_imag.

ii) Composite real-valued representation: An n-dimensional complex
    vector x is represented by a single 2n-dimensional real vector
    x_comp obtained by stacking x_real on top of x_imag.  The
    associated covariance matrix is represented by a 2n x 2n real
    matrix V_comp.

iii) Augmented complex-valued representation: An n-dimensional complex
     vector x is represented by a 2n-dimensional complex vector x_aug
     obtained by stacking x on top of its complex conjugate.  The
     associated covariance matrix is represented by a 2n x 2n complex
     matrix V_aug.

Equation numbers refer to
https://halldweb.jlab.org/doc-private/DocDB/ShowDocument?docid=6125&version=3
"""

from __future__ import annotations

import functools
import numpy as np
import nptyping as npt


# always flush print() to reduce garbling of log files due to buffering
print = functools.partial(print, flush = True)


# conversions to minimal real-valued representation

def minimalCovMatricesFromCompositeCov(
  V_comp: npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Float64],
) -> tuple[
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-real part
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-imag part
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # imag-imag part
]:
  """Extracts minimal real-valued covariance matrices from composite real-valued covariance matrix"""
  n = V_comp.shape[0] // 2
  V_reRe = V_comp[:n, :n]  # Eq. (11)
  V_reIm = V_comp[:n, n:]
  V_imIm = V_comp[n:, n:]
  return (V_reRe, V_reIm, V_imIm)

def directAndComplementaryMatricesFromAugmented(
  augmented: npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Complex128],  # Jacobian or covariance matrix in augmented representation
) -> tuple[npt.NDArray[npt.Shape["n, n"], npt.Complex128],   # direct matrix
           npt.NDArray[npt.Shape["n, n"], npt.Complex128]]:  # complementary matrix
  """Extracts complex-valued direct and complementary matrices from augmented complex-valued matrix"""
  n = augmented.shape[0] // 2
  direct        = augmented[:n, :n]  # Eq. (49)
  complementary = augmented[:n, n:]
  return (direct, complementary)

def minimalCovMatricesFromAugmentedCov(
  V_aug: npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Complex128],
) -> tuple[
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-real part
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-imag part
  npt.NDArray[npt.Shape["n, n"], npt.Float64],  # imag-imag part
]:
  """Extracts minimal real-valued representation matrices from augmented complex-valued matrix"""
  V_Hermit, V_pseudo = directAndComplementaryMatricesFromAugmented(V_aug)
  V_reRe = (V_Hermit.real + V_pseudo.real) / 2  # Eq. (41)
  V_reIm = (V_pseudo.imag - V_Hermit.imag) / 2
  V_imIm = (V_Hermit.real - V_pseudo.real) / 2
  return (V_reRe, V_reIm, V_imIm)


# conversions to composite real-valued representation

def compositeVectorFromComplex(
  complexVec: npt.NDArray[npt.Shape["n"], npt.Complex128],
) -> npt.NDArray[npt.Shape["2 * n"], npt.Float64]:
  """Constructs composite real-valued vector from complex-valued vector by stacking real parts on top of imaginary parts"""
  return np.block([  # Eq. (10)
    complexVec.real,
    complexVec.imag,
  ])

def compositeCovMatrixFromMinimalCov(
  V_reRe: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-real part
  V_reIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-imag part
  V_imIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # imag-imag part
) -> npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Float64]:
  """Constructs real-valued composite covariance matrix from minimal real-valued covariance representation"""
  return np.block([  # Eq. (11)
    [V_reRe,   V_reIm],
    [V_reIm.T, V_imIm],
  ])


# conversions to augmented complex-valued representation

def augmentedVectorFromComplex(
  complexVec: npt.NDArray[npt.Shape["n"], npt.Complex128],
) -> npt.NDArray[npt.Shape["2 * n"], npt.Complex128]:
  """Constructs augmented complex-valued vector from complex-valued vector by stacking vector on top of its complex conjugate"""
  return np.block([
    complexVec,
    complexVec.conj(),
  ])

def hermitianAndPseudoCovMatricesFromMinimalCov(
  V_reRe: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-real part
  V_reIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-imag part
  V_imIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # imag-imag part
) -> tuple[npt.NDArray[npt.Shape["n, n"], npt.Complex128],   # direct matrix
           npt.NDArray[npt.Shape["n, n"], npt.Complex128]]:  # complementary matrix
  """Constructs complex-valued direct and complementary covariance matrices from minimal real-valued covariance representation"""
  V_Hermit = V_reRe + V_imIm + 1j * (V_reIm.T - V_reIm)  # Eq. (42)
  V_pseudo = V_reRe - V_imIm + 1j * (V_reIm.T + V_reIm)
  return (V_Hermit, V_pseudo)

def augmentedMatrixFromDirectAndComplementary(
  direct:        npt.NDArray[npt.Shape["n, n"], npt.Complex128],  # e.g. Jacobian or Hermitian covariance matrix
  complementary: npt.NDArray[npt.Shape["n, n"], npt.Complex128],  # e.g. coordinate-conjugate Jacobian or pseudo-covariance matrix
) -> npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Complex128]:
  """Constructs 2n x 2n augmented complex-valued matrix from two n x n complex-valued matrices: a direct and a complementary matrix"""
  return np.block([  # Eqs. (49) and (51)
    [direct,               complementary],
    [complementary.conj(), direct.conj()],
  ])

def augmentedCovMatrixFromMinimalCov(
  V_reRe: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-real part
  V_reIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # real-imag part
  V_imIm: npt.NDArray[npt.Shape["n, n"], npt.Float64],  # imag-imag part
) -> npt.NDArray[npt.Shape["2 * n, 2 * n"], npt.Complex128]:
  """Constructs augmented complex-valued matrices from minimal real-valued representation"""
  V_Hermit, V_pseudo = hermitianAndPseudoCovMatricesFromMinimalCov(V_reRe, V_reIm, V_imIm)
  return np.block([  # Eq. (49)
    [V_Hermit,        V_pseudo       ],
    [V_pseudo.conj(), V_Hermit.conj()],
  ])
