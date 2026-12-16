# Numerical methods

The outline of the sample fixes where the two insulating branes meet the AdS
boundary. To find how they bend on the way to the horizon, we solve the static
Einstein–Maxwell equations in one period of the channel at temperature $T$ and
chemical potential $\mu$. The steady electric and heat fluxes then follow from
a two-dimensional calculation on the horizon, whereas the current profiles
across the sample require a second, linear calculation throughout the bulk.

```text
wall profiles, T, mu, wall scalar gradient
        |
        v
mapped planar brane             straight planar brane
        |                                 |
        v                                 v
Fourier-Chebyshev residual       approximate inverse by mode
        |                                 |
        +----------> Newton-GMRES <-------+
                          |
                          v
             bulk, brane and horizon checks
                          |
                          v
                 horizon streams --------> DC fluxes
                          |
                          v
              stationary bulk response --> boundary profiles
```

## Geometry and choice of gauge

Let $Y_\pm(x)$ be the upper and lower edges, of period $\ell$ and mean positions
$\pm W/2$. We work on the strip $-W/2\le y\le W/2$, on which the physical
transverse coordinate at the AdS boundary is

$$
Y=C_0(x)+H_0(x)y,\qquad C_0=\frac{Y_++Y_-}{2},\qquad H_0=\frac{Y_+-Y_-}{W}.
$$

For straight reflecting walls the equilibrium is a slice of the planar
Reissner–Nordström (RN) black brane. With $s=z/z_h$, its metric and potential are

$$
d\bar s^2=\frac{L^2}{z^2} \left[-f\,dt^2+dx^2+dY^2+\frac{dz^2}{f}\right], \qquad \bar A_t=\mu(1-s),
$$

$$
f=1-(1+Q^2)s^3+Q^2s^4,\qquad Q^2=\frac{\kappa^2\mu^2 z_h^2}{2g_F^2 L^2},\qquad 4\pi Tz_h=3-Q^2 .
$$

The last two relations fix $z_h$ at the prescribed sources. We keep the couplings
explicit, although the paper uses $L=g_F^2=1$ and $\kappa^2=1/2$.

For curved walls we pull this solution back under $Y=C(z,x)+H(z,x)y$. To extend
$C_0$ and $H_0$ into the bulk we multiply each Fourier harmonic of wave number
$k=2\pi n/\ell$ by $(1+qz)e^{-qz}$, where $q=|k|/\sqrt{2}$. This leaves the outline unchanged
and gives $\partial_zY=0$ at the boundary, while allowing short ripples in the
coordinates to die away over a distance of order $1/|k|$. The resulting reference
metric still solves the bulk equations, but a curved surface of constant $y$ in
this metric generally has nonzero extrinsic curvature. We use this mapped
metric to fix the gauge throughout the solve. The straight strip in the right
branch of the diagram serves a different purpose, as an approximation to the
linear problem at each Newton step.

We set $\rho=r^2=1-s$ and write $f=r^2\hat f$, so that the horizon is at $r=0$
and the AdS boundary at $r=1$. In these coordinates the
[metric ansatz](https://github.com/jackhfarrell/holograpy/blob/main/src/holograpy/spectral/static_metric.py)
takes a simple form in terms of two spatial one-forms,

$$
\omega_x=dx+rU\,dr,\qquad \omega_y=dY+B\,dx+rF\,dr ,
$$

$$
\frac{z^2}{L^2}ds^2=Z\left[-r^2\hat f e^{\rho\theta}dt^2+\frac{4z_h^2}{\hat f}dr^2\right]+X\omega_x^2+e^{\ell_Y}\omega_y^2,\qquad A_t=\mu\rho V .
$$

Here $X=e^{\ell_X}$, $Z=e^{\ell_Z}$ and $V=e^{\ell_V}$. The eight unknowns
$(\theta,\ell_Z,\ell_X,\ell_Y,U,F,B,\ell_V)$ vanish in the reference solution.
They are smooth functions of $\rho$ at the horizon, where $\hat f(0)=4\pi Tz_h$.
Since the same $Z$ multiplies the radial and time terms, the Euclidean section
there is a smooth polar plane with angle $2\pi Tt_E$ for any finite $\theta$.
The factors of $r$ in the shifts and of $r^2$ in $A_t$ make the corresponding
one-forms regular at its origin.

### Reference connection and field derivatives

Only one row of the coordinate Jacobian differs from the identity. With
$Y_i=\partial_iY$, the reference connection in the computational coordinates
therefore follows from

$$
B^\alpha_{ij}=\Gamma^\alpha_{\beta\gamma,\mathrm{RN}} \partial_i X^\beta\partial_j X^\gamma+\delta^\alpha_Y\partial_i\partial_jY, \qquad \bar\Gamma^y_{ij}=\frac{B^Y_{ij}-Y_x B^x_{ij}-Y_r B^r_{ij}}{H},
$$

where the other three rows of $\bar\Gamma$ equal those of $B$. In
`warped.pull_back_rn_connection` we differentiate this triangular solve as well,
which requires the third derivatives of the map. We store $H$, $H_x$ and
$H_r/r=2H_\rho$, and the analogous three quantities for $C$, through second
order on the $(r,x)$ grid. Forming $C_i+yH_i$ for $i=x,r$ keeps a moving
centerline regular at $y=0$, even when its displacement is smaller than
machine precision relative to the mean width.

In a checkpoint the axes are field, radial mode, longitudinal point and
transverse mode. The field order in `spectral/layout.py` follows the ansatz,
$(\theta,\ell_Z,\ell_X,\ell_Y,U,F,B,\ell_V)$, where `log_Y` denotes
$\ell_Y$, the logarithm of the coefficient of $\omega_y^2$ inside the
conformal factor. The two radial shifts $U$ and $F$ have dimensions of
length, so we divide their matching conditions by $z_h$.

For each field $u$ on a radial patch, the derivative panel at each
collocation point is

$$
(u,u_r,u_x,u_y,u_{rr},u_{xx},u_{yy},u_{rx},u_{ry},u_{xy}).
$$

The planar RN preconditioner needs only the first seven entries, since its
principal part contains no mixed derivatives. For the full equations we
reorder the derivatives to follow the spatial coordinates $(x,r,y)$ of
the spacetime metric in $(t,x,r,y)$. In `static_metric.evaluate_static_metric`,
each `SpatialJet` carries the scalar, its gradient and its symmetric Hessian.
Products and exponentials apply the second-order chain rule, with real
entries for a residual and complex entries for a variation. The
diagonal planar factors depend on $r$ alone, so `warped.planar_rn_geometry` tabulates
them and their derivatives before the point loop. In the tensor arrays
the derivative indices come first, and only the two derivative axes of
`metric_hessian` omit the time coordinate.

### Einstein–DeTurck equations and physical residuals

Writing $F_{MN}=(dA)_{MN}$ for the Maxwell field strength, we define the Einstein
defect and DeTurck vector by

$$
E_{MN}=R_{MN}+\frac{3}{L^2}g_{MN} -\frac{\kappa^2}{g_F^2} \left(F_{MP}F_N{}^P-\frac14 g_{MN}F_{PQ}F^{PQ}\right),
$$

$$
\xi^M=g^{PQ}\left(\Gamma^M_{PQ}-\bar\Gamma^M_{PQ}\right).
$$

We solve $E_{MN}-\nabla_{(M}\xi_{N)}=0$ and
$\partial_M(\sqrt{-g}\,F^{Mt})=0$. Subtracting the gauge term leaves
$-g^{ij}\partial_i\partial_j g_{MN}/2$ as the principal part of the static
metric equations, which are therefore elliptic in the exterior. We check
$E_{MN}$ and $\xi^M$ separately after solving.

The cancellation can be made explicit. Lower the leading Christoffel index,
$\Gamma_{iab}=g_{ij}\Gamma^j_{ab}$, and let $T^i=g^{cd}\bar\Gamma^i_{cd}$,
where the trace uses the physical inverse metric. The gravitational operator
in `static_tensors.compute_harmonic_ricci` takes the form

$$
R_{ab}-\nabla_{(a}\xi_{b)} = -\tfrac12 g^{cd}\partial_c\partial_d g_{ab} + g^{cd}\Gamma_{iad}\Gamma^i_{bc} - (\partial_{(a}g^{cd})\Gamma_{b)cd} + \tfrac12(\mathcal L_T g)_{ab}.
$$

The indices in this identity are spacetime indices. Staticity removes all
time derivatives, although terms with time indices on the connection still
contribute. In the physical audit, `static_tensors.compute_ricci_tensor`
evaluates the ordinary Ricci tensor directly,

$$
R_{ab}=\partial_c\Gamma^c_{ab}-\partial_b\Gamma^c_{ac} +\Gamma^c_{cd}\Gamma^d_{ab}-\Gamma^c_{bd}\Gamma^d_{ac}.
$$

Both paths use the same Maxwell stress and electric divergence. The tests
also check these against contractions of the full antisymmetric field
strength, and compare the harmonic operator with $R-\mathcal L_\xi g/2$
on a perturbed metric for which $\xi$ is nonzero.

### Boundary and wall conditions

At $r=1$ we set all eight corrections to zero, fixing the flat physical metric
and uniform potential. On a reflecting brane with outward normal $n$ we impose

$$
K_{ab}=0,\qquad n_M F^{Mt}=0,\qquad \xi^y=F=B=0 .
$$

The four independent static components of $K_{ab}$ and the electric condition
express reflection and insulation. The last three conditions fix the gauge,
with $F$ here denoting the radial shift in $\omega_y$. For mirror-related edges
we can solve on $y\ge0$, since $F$ and $B$ are odd across the midline and the
other six fields are even.

If the wall carries an anchored scalar, we solve $\nabla_h^2\chi=0$ on its
induced metric $h_{ab}$ at each trial geometry, with $\chi-k_Wx$ periodic,
zero at the AdS boundary and regular at the horizon. Its stress replaces the
first wall condition by

$$
K_{ab}=L\left(\partial_a\chi\,\partial_b\chi -\frac14 h_{ab}h^{cd}\partial_c\chi\,\partial_d\chi\right).
$$

## Spectral equations on the strip

We sample $x$ at an odd number $N_x$ of equally spaced points, so that every
nonzero Fourier mode has a distinct partner at the opposite wave number.

In $\rho$ and $y$ we divide the strip into patches, which can be made very thin
near the corners where the branes meet the AdS boundary. If $\sigma$ and $\eta$
map the two intervals of a patch linearly to $[-1,1]$, each correction has the
expansion

$$
u(\rho,x_j,y)=\sum_{m,n} c_{mn}(x_j)T_m(\sigma)T_n(\eta).
$$

We retain the Chebyshev coefficients, since on a patch of width $\Delta y$ a
mode barely visible in the field values can contribute appreciably to a second
derivative through the factor $(\Delta y)^{-2}$. We differentiate the basis
functions before summing, using $\partial_x\to ik$ in Fourier space and

$$
\partial_r=2r\partial_\rho,\qquad \partial_r^2=2\partial_\rho+4\rho\partial_\rho^2 .
$$

The evaluation and derivative matrices act directly on the coefficients, using
NumPy matrix products in the two Chebyshev directions. In the periodic direction
we use the Fourier differentiation matrix through $N_x=257$, beyond which we
apply the multipliers $ik$ and $-k^2$ to a real transform with `scipy.fft`.
The inverse transform always receives the odd grid length.

Chebyshev–Lobatto points include both ends of each interval, except on the
first radial patch, where a Radau grid omits the horizon. Evenness in $r$
already enforces regularity, so we can avoid evaluating singular polar
expressions at $r=0$ and recover the horizon fields from $T_m(-1)=(-1)^m$.
The argument of `grid.radial.interpolate` is always $\rho$, even when we
want derivatives with respect to $r$. The two grids use different radial
data, as summarized below.

| Grid | Radial samples | Action of the derivative matrices |
| --- | --- | --- |
| Equilibrium | `r` omits the horizon and includes the AdS boundary | `D_r` and `D_rr` take modal coefficients to first and second derivatives in $r$. |
| Bulk transport | `rho` includes both endpoints | `D_rho` differentiates nodal values in $\rho$. |

Where two equilibrium patches meet, the equations at the two copies of the
endpoint enforce continuity of the field and its first derivative. Where
two interfaces cross, the radial matching conditions take precedence.

Each `ChebyshevAxis` stores the evaluation and two derivative matrices,
with patch slices indexing the coefficients directly. To continue onto
a split mesh we re-expand $T_n(a\sigma+b)$ by recurrence within the parent
patch. The Fourier projection uses the Dirichlet kernel
$\sin((2m+1)\pi u)/\sin(\pi u)$, where $u=(x'-x)/\ell$ and $m$ is the
highest retained mode. Reducing $u$ modulo one and taking a ratio of sinc
functions gives the coincident-point limit without a third array dimension
for the modes.

To form the [equilibrium residual](https://github.com/jackhfarrell/holograpy/blob/main/src/holograpy/spectral/equilibrium.py)
we evaluate nonlinear products at the collocation points and rescale the
equations to remove known coordinate singularities. For
example, the $tt$ and $rr$ Einstein–DeTurck components carry weights $z^2/r^2$
and $s^2$, respectively. At neutrality $A_t$ vanishes identically, so we fix
$\ell_V=0$ in place of the otherwise empty Maxwell equation.

```text
Residual(c)
    for each radial patch
        evaluate u, first derivatives and second derivatives from c
        form the metric, potential and their derivatives at each point
        evaluate the weighted Einstein-DeTurck and Maxwell equations
        substitute the wall or reflection conditions and the AdS data
    at each join, set the jumps in u and its normal derivative to zero
    if k_W is nonzero, solve for the wall scalar and subtract its stress
    at neutrality, replace the electric equations by the coefficients of ℓ_V
    return the assembled residual
```

## Newton iteration and preconditioning

### The Newton equation

Let $c$ collect the coefficients of the eight fields
and $\mathcal R(c)$ the full spectral residual on the mapped channel. Starting
from the mapped RN solution, or continuing from a nearby equilibrium, we solve
at each Newton step

$$
J\,\delta c=-\mathcal R(c),\qquad J=D\mathcal R(c).
$$

We linearize about the current iterate, so $J$ includes the coupling between
Fourier modes induced by the walls, the patch matching conditions and, when
present, the response of the wall scalar to the metric. We need only the action
of $J$ on a direction $p$, which we obtain by complex-step differentiation,

$$
Jp=\frac{\operatorname{Im}\mathcal R(c+i\epsilon p)}{\epsilon}+O(\epsilon^2),\qquad \epsilon=10^{-30}.
$$

We differentiate the fields and $p$ separately, using the same spectral
derivatives as in $\mathcal R$, and combine them when evaluating the nonlinear
expressions. The imaginary part gives the variation without subtracting nearly
equal residuals.

The Newton operator borrows the current coefficients during GMRES, while
the line search writes trial values into a separate vector. For each product
we recompute the background and direction derivatives on one radial patch
at a time. We skip the points where matching will replace the bulk equations,
whereas the physical audit visits both traces at every join. The saved
background retains neither the derivative panels nor the strip factors.

When the wall scalar is present, let $A(c)\psi=b(c)$ be the collocation
equation for the periodic part $\psi=\chi-k_W x$. At each Newton iterate we
factor the real wall operator once with SuperLU. For each direction we
differentiate its coefficients by complex step and solve

$$
A\,\delta\psi=\delta b-(\delta A)\psi .
$$

Here the matching and Dirichlet rows have zero variation. We apply
$\delta A$ to the frozen polynomial by matrix products, which avoids forming
a new sparse matrix. The variation of the stress includes both the change of
metric and $\delta\psi$. Each line search trial and independent audit still
solves the full scalar problem on its own geometry.

### The planar preconditioner

On thin patches, second derivatives amplify some
directions by many orders of magnitude relative to others. To accelerate GMRES
we construct an approximate inverse $M$ of $J$. Only in constructing $M$ do we
replace the current geometry by the straight RN strip at the same $T$ and $\mu$.
Translation invariance then reduces the approximate linear problem to independent
two-dimensional problems, one for each longitudinal wave number $k$,

$$
P(k)=P_0+ikP_1-k^2P_2 .
$$

In these [preconditioning matrices](https://github.com/jackhfarrell/holograpy/blob/main/src/holograpy/spectral/preconditioning.py),
we retain the strip boundary and matching conditions, use short finite differences
within each patch and decouple the $U$ and $B$ equations from the other fields
and from one another. We reuse the sparse LU factors throughout Newton iteration,
with nearby high harmonics sharing a factorization on large grids. We scale
each row by the reciprocal of its largest absolute entry and apply the
same scaling to the source. The public SciPy real FFT gives one strip per
nonnegative frequency. Each group of adjacent modes that shares a
factorization supplies several columns to one SuperLU
solve, with both quadratures packed together when the factor is real.
We obtain the coefficients of $P$ by applying the same bulk and wall rows
as in Newton to elementary variations at RN, where the mixed principal
derivatives vanish.

```text
Apply M to b
    Fourier transform b along x
    for each k, solve P(k) w_k = b_k with the saved factors
    transform w back to x and expand it in the patch polynomials
    return the resulting coefficient correction
```

### Krylov iteration and line search

With right preconditioning we write $\delta c=Mw$,
so that GMRES solves $JMw=-\mathcal R(c)$. For each trial direction, $M$
first estimates a correction by independent strip solves, and $J$ then
evaluates its effect on the fully coupled channel. Thus the linear residual
minimized by GMRES is $\Vert J\delta c+\mathcal R(c)\Vert_2$. The line search, in
turn, evaluates the nonlinear equations at the proposed new fields.

```text
Newton iteration
    while max |R(c)| exceeds tolerance
        freeze J = DR(c) at the current fields
        solve J M w = -R(c) by restarted GMRES
        set dc = M w and check ||J dc + R(c)||_2
        try a = 1, 1/2, 1/4, ... until
            ||R(c + a dc)||_2 <= (1 - 0.0001 a) ||R(c)||_2
        set c <- c + a dc, or stop if no trial succeeds
```

SciPy GMRES acts on the composed `LinearOperator` $JM$. The relative
tolerance is $\min(10^{-2},\max(10^{-8},0.1\sqrt{\Vert \mathcal R\Vert_\infty}))$,
with an absolute floor of one hundredth of the Newton tolerance. We count
inner iterations with the `pr_norm` callback, while `maxiter` counts restart
cycles. Before accepting a correction we evaluate the original linear residual
independently. These extra Jacobian products do not count as Arnoldi iterations.

With `recycled=True` we use SciPy LGMRES with the same adaptive tolerance,
retaining up to three previous cycle corrections in the right-preconditioned
coordinates. We apply the current $JM$ to them afresh. Each augmented cycle
uses at most `restart` directions, including recycled directions, leaving at
least one slot for a new direction. Both solvers use double precision.
If the cycle budget runs out, only the recycled variant can try the incomplete
correction in the line search. Both require $\Vert \mathcal R\Vert_\infty$ to reach
the prescribed Newton tolerance, by default $10^{-8}$.

## Checks on the equilibrium

Even an exact zero of the discrete equations can leave a large Einstein
defect between collocation points. We therefore evaluate the original field
equations on the solution grid and again with $2N_x-1$ longitudinal points
and each patch order raised by three. We keep the interpolant fixed, since
solving again would obscure the defect of the candidate solution.

In the bulk we measure the largest orthonormal component of $L^2 E_{MN}$,
the proper length $L|\xi|$, the Maxwell divergence, the junction defect and
the normal electric flux. At the horizon we reconstruct the metric and its
derivatives in regular Cartesian coordinates $u+iv=r\exp(2\pi iTt_E)$
and evaluate the Einstein, DeTurck and junction defects at the origin using
Euclidean tensor norms. This checks a surface on which we imposed no collocation
equations. In addition to Newton convergence, transport requires that on both grids
the dimensionless physical defects be at most $10^{-3}$, with the tighter
bound $10^{-4}$ on $L|\xi|$.

In `Background.diagnostics`, the entries `solved` and `dense` give the bulk
checks on the original and enriched grids, respectively, while `horizon`
and `dense_horizon` give the corresponding horizon checks. The flag `converged` reports
Newton convergence alone, whereas `accepted` also requires the physical
checks for a newly solved equilibrium. To change the coefficients for a
continuation, use `editable_copy()` and pass the result as `seed` to
`solve_background`, which recomputes the checks on the new solution.

A complementary check in the planar limit is to project the RN Jacobian
onto a single sinusoidal metric perturbation.
At neutrality its horizon response can be compared with the independent
radial integration of the gauge-invariant master field.

## Electric and heat transport

### Horizon streams and dissipation

The stationary constraints on the horizon describe an incompressible charged
fluid. We evaluate the equilibrium on a separate transport grid, writing
$g_{ij}$ for the induced spatial metric, $g_H=\det g_{ij}$ and $\rho_H$ for
the charge per unit proper area. For example, dividing the radial electric flux
density by $\sqrt{g_H}$ gives

$$
\rho_H=\frac{\mu z_h}{g_F^2 L^2}\left.\frac{V}{Z}\right|_{r=0}.
$$

Both the velocity $v^i$ and the total electric current $j_H^i$ are divergence
free. The incoherent current $J^i=j_H^i-\rho_H v^i$ need not be, since the
drift can carry charge between regions of different $\rho_H$. We therefore
introduce streams for the two conserved flows, with $\varepsilon^{xy}=1$,

$$
\sqrt{g_H}\,v^i=\varepsilon^{ij}\partial_j\psi_v,\qquad \sqrt{g_H}\,j_H^i=\varepsilon^{ij}\partial_j\psi .
$$

Each stream is constant along each wall, which enforces no penetration while
leaving the tangential velocity free. Taking the difference between the upper
and lower wall values gives $\Phi_v=\Delta\psi_v$ and $I=\Delta\psi$. Since
the drift carries entropy density $4\pi\eta_0$, where $\eta_0=1/(2\kappa^2)$
is the horizon shear viscosity, $I_Q=4\pi T\eta_0\Phi_v$. At fixed jumps the
[horizon Stokes equations](https://github.com/jackhfarrell/holograpy/blob/main/src/holograpy/spectral/_stokes.py)
follow by minimizing the power dissipated over one period,

$$
\mathcal P=\int_H dA\left(2\eta_0 e_{ij}e^{ij}+g_F^2 J_iJ^i\right)+\mathcal P_{\rm wall},\qquad e_{ij}=\nabla_{(i}v_{j)} .
$$

In `HorizonStokes`, `current` rotates the stream gradient, `velocity` divides
the result by $\sqrt{g_H}$, and `density` denotes the coordinate density
$\sqrt{g_H}\rho_H$. The method `dissipated_power` evaluates the integral above, while
`power_variations` differentiates $\mathcal P/2$ by applying the transposes of
the strain and stream maps in reverse order. The mixed strain occurs twice
in the contraction, which accounts for the factors of two in `strain_metric`.

For reflecting walls $\mathcal P_{\rm wall}=0$, so variation gives zero tangential
traction. An anchored scalar adds $(L/\kappa^2)\int d\ell_h\,(v^x\partial_x\chi_h)^2$
on each wall, where $d\ell_h$ is proper length. We integrate the quadratic
form on a finer grid than the trial streams to resolve products of the fields,
and solve the resulting symmetric linear equations by preconditioned conjugate
gradients. Both horizon problems use SciPy CG. We check the weak equations
directly and, if the recursive residual has underestimated the defect, use
the remaining iteration budget to solve for a correction. We evaluate the
two contributions to the residual separately, since high derivatives can
amplify roundoff in the sum of the streams.

```text
For prescribed fluxes
    for (Phi_v, I) in {(1, 0), (0, 1)}
        give each stream its prescribed jump with a linear function of y
        minimize P over corrections vanishing at both walls
        retain v^x and J^x

For an isothermal electric drive at finite density
    fix I = 1 and minimize P also over Phi_v
    E_unit <- P_min / ℓ
    multiply both streams by E_x / E_unit
```

The derivative of $\mathcal P/2$ with respect to $I_Q$ at fixed $I$ gives
the temperature drop divided by $T$. Allowing $\Phi_v$ to vary therefore
sets this drop to zero, leaving only the electrical power $I E_x\ell$.
For a straight charged strip with perfectly reflecting walls, uniform drift
can carry the entire current without dissipation, so a nonzero field has no
finite steady response. At neutrality the electric field drives no momentum.
We then solve the scalar conduction problem on the horizon by requiring
$g_F^2 j_{H\,i}\,dx^i$ to be curl free and fixing its period integral to $E_x\ell$.

### Propagation from the horizon to the boundary

To recover local boundary currents we extend the electric and heat streams
$\psi$ and $\psi_Q$ through the bulk, with $\psi_Q=4\pi T\eta_0\psi_v$ at the
horizon. We write the stationary metric as $-N^2(dt+a)^2+\gamma$ and the field
strength as $-(dt+a)\wedge(dA_t+E)+\mathcal H$ to linear order, where
$E=E_x\,dx$. The spatial Maxwell and mixed Einstein equations then give

$$
d\psi=-\frac{N}{g_F^2}\star_\gamma\mathcal H,\qquad d\psi_Q+A_t\,d\psi=-\frac{N^3}{2\kappa^2}\star_\gamma da ,
$$

where the spatial orientation is $(\rho,x,y)$. Substitution into
$d\mathcal H=dA_t\wedge da$ and $d(da)=0$ gives two coupled scalar equations,
of which only the Maxwell equation is needed at neutrality. We solve this
boundary value problem on the computed channel geometry, fixing the horizon
streams, keeping their wall values constant at every depth and imposing zero
magnetic field and zero curl of the metric source at the AdS boundary.

For either one-form $\alpha$ let $q$ be its regularized dual flux, computed
by `BulkStreamProblem.flux`. The common derivative in the two Bianchi equations
is $\rho\partial_\rho q^\rho+\partial_x q^x+\partial_y q^y$. At neutrality
we need only $\alpha=d\psi$, whereas at finite density the same map also acts
on $d\psi_Q+A_t\,d\psi$. We differentiate the prescribed linear stream
analytically and subtract constant offsets from the fluxes before taking
spectral derivatives, since roundoff in a large uniform flow can otherwise
overwhelm its spatial modulation.

At neutrality, `_solve_neutral_horizon` first fixes the stream jump to one,
then rescales the resulting current so that the mean electric field equals
the applied drive. In `_solve_neutral_bulk` the unknown is the departure
from the linear stream, whose slope is the section current divided by $W$.
We integrate the reconstructed longitudinal current across the width at
each $(\rho,x)$, so that we can check its constancy independently of the
prescribed wall jump.

At finite density, `_lift_horizon_streams` projects the two horizon streams
onto the bulk grid and extends them unchanged along $\rho$. The correction
vanishes on the horizon and at both walls by construction. We evaluate
the two equations on the extension and the correction separately, including
at the horizon where the prescribed stream values replace the equations.

Here GMRES uses a separate preconditioner, obtained from the stream equations
on the planar brane. For the neutral bulk equations we assemble the radial
and transverse stencils once as sparse Kronecker products and shift the
interior diagonal for each wave number. The charged bulk equations retain
their coupled planar inverse, with a separate check of both stream equations.

### Reconstructing and checking the current

At the boundary the mapped flux density $(\partial_y\psi,-\partial_x\psi)$
gives the Cartesian current

$$
j^x=\frac{\partial_y\psi}{H_0},\qquad j^Y=-\partial_x\psi+(C_0'+yH_0')j^x ,
$$

and likewise for heat. In a straight neutral strip this gives $j^x=E_x/g_F^2$
and $I=WE_x/g_F^2$. More generally, integrating $j^x\,dY$ across the sample
recovers the horizon flux because the wall values of the stream are independent
of depth. This identity holds even for a poorly resolved profile, so estimating
the error in a local current requires comparing the profiles themselves as the
transport grid is refined.

The following example, run from the repository root, holds the charged
equilibrium fixed while doubling the number of radial intervals, so that
we can compare both Cartesian currents at the same boundary points.

```python
import numpy as np
import holograpy as hp

background = hp.load_background("examples/data/wall-slice.npz")
resolution = dict(longitudinal_points=17, transverse_intervals=24)
coarse = hp.charged_current(background, radial_intervals=16, **resolution)
fine = hp.charged_current(background, radial_intervals=32, **resolution)
if not (coarse.converged and fine.converged):
    raise RuntimeError("Both transport solves must converge before comparing profiles")

for name in ("cartesian_current", "cartesian_heat_current"):
    profile = getattr(fine, name)
    difference = np.max(np.abs(profile - getattr(coarse, name)))
    print(name, difference / np.max(np.abs(profile)))
```

Here the denominator is the largest absolute component of the fine profile,
so a zero of the local current causes no singularity. This comparison tests
radial resolution alone. To test the other two directions, increase their
resolutions separately and compare the profiles at common physical points.
