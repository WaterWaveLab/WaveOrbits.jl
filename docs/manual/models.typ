// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Orbit formulations and model catalogue <models>

Every algorithm in `WaveOrbits` implements one of eight canonical differential-equation orbit formulations catalogued in `docs/models.json`. Each entry below records the governing equations, symbol definitions, assumptions, domain of use, exact conservation laws, benchmark analytical solutions, primary literature citations, and public Julia entry points from a single shared source synchronized with the online model catalogue.

#model("gauss-collocation")

For the complete proof of $O(h^(2 m))$ endpoint superconvergence, $O(M)$ local stage condensation, and Russell--Christiansen mesh equidistribution, see @thm-superconvergence, @thm-condensation, and @thm-equidistribution in @collocation.

#model("periodic-orbits-floquet")

For the proof of Hamiltonian unfolding invariance ($lambda = 0$) and product-free periodic-QR Floquet multiplier preservation, see @thm-unfolding and @thm-periodic-qr in @collocation.

#model("rational-chebyshev-ultraspherical")

For the exact algebraic chain-rule differentiation operators, ultraspherical conversion recurrences, and the verified normalization correction to Equation (2.2) of @Olver2013, see @thm-tb-diff, @thm-ultraspherical, and @rem-olver-correction in @spectral.

#model("harmonic-balance-aft")

For the alias-free Alternating Frequency--Time sampling threshold and the frequency-domain Hill stability proof, see @thm-aft-dealiasing and @thm-hill-floquet in @hbm.

#model("homoclinic-projection")

For the proof of Beyn's quadratic exponential truncation bound, orthogonal Procrustes Schur continuation, and bounded-adjoint orthogonality, see @thm-beyn-projection and @thm-bounded-adjoint in @homoclinic.

#model("reversible-hamiltonian-solitary")

For the spectral proof of the Belyakov transition at $P = -2$, the exact algebraic factorization proving the Champneys--Groves fifth-order Korteweg--de Vries orbit flip, and the verified derivative erratum on p. 258 of @Doedel2012, see @thm-belyakov, @thm-cg-orbit-flip, and @rem-doedel-erratum in @homoclinic.

#model("lin-multipulse")

For the Lyapunov--Schmidt derivation of Lin's gap-closing equations and quantized saddle-focus pulse separations, see @thm-lin-gap in @homoclinic.

#model("multisegment-variational")

For the exact hybrid cycle period proof, Stuart--Landau Phase Response Curve invariance, and superconvergent linear parameter sensitivity, see @thm-hybrid-cycle, @thm-prc-invariance, and @thm-variational-sensitivity in @multisegment.
