# Wall models

```@meta
CurrentModule = Oblique
```

A large-eddy simulation that resolves a wall needs its first cell at about one
wall unit, ``y^+ = y u_\tau / \nu \approx 1``, and cells spaced in wall units
along the wall too, so its cost grows nearly as the Reynolds number squared.
A wall model takes the wall's shear and heat flux from the law of the wall at
the cell beside each face instead, which may lie tens of wall units out, so the
mesh need resolve the outer layer alone [Larsson2016](@cite). The model is the
wall condition's: `NoSlipWall(model = WallFunction())` or
`NoSlipWall(model = EquilibriumWall())`, with any subgrid model in the flow or
with none, wall-modelled implicit LES.

## The laws of the wall

The mean velocity parallel to a wall in wall units, ``u^+ = U / u_\tau``, is a
function of the distance in wall units, ``y^+``. Spalding's single formula
[Spalding1961](@cite) gives it through the viscous sublayer, the buffer layer
and the log layer at once, inverted:

```math
y^+ = u^+ + e^{-\kappa B} \left( e^{\kappa u^+} - 1 - \kappa u^+ - \frac{(\kappa u^+)^2}{2} - \frac{(\kappa u^+)^3}{6} \right),
```

``\kappa = 0.4``, ``B = 5.5``; the bracket is summed as the exponential's series
from its fourth power where ``\kappa u^+ < 0.5``, since its terms nearly cancel
in the viscous sublayer. Reichardt's law [Reichardt1951](@cite) is explicit in
``y^+``,

```math
u^+ = \frac{\ln(1 + \kappa y^+)}{\kappa} + c \left( 1 - e^{-y^+/\eta} - \frac{y^+}{\eta} e^{-b y^+} \right),
```

``\kappa = 0.4``, ``c = 7.8``, ``\eta = 11``, ``b = 0.33``, and the log law in two
layers is ``u^+ = y^+`` below the crossing near ``y^+ = 11`` and ``\ln(y^+)/\kappa +
B`` above. The mixing-length law of an equilibrium layer [CabotMoin2000](@cite),
in Kawai and Larsson's constants [KawaiLarsson2012](@cite), integrates the
stress held constant across the layer, ``(\nu + \nu_t)\, dU/dy = u_\tau^2``, with
a mixing length damped as van Driest's:

```math
u^+ = \int_0^{y^+} \frac{dy'}{1 + \kappa y' D(y')}, \qquad
T^+ = \int_0^{y^+} \frac{dy'}{1/Pr + \kappa y' D(y')/Pr_t}, \qquad
D = \left(1 - e^{-y^+/A^+}\right)^2,
```

``\kappa = 0.41``, ``A^+ = 17``, ``Pr_t = 0.9``. Each integral is taken by the
midpoint rule on intervals equal in ``\log(1 + y^+/y_0^+)``, ``y_0^+ = 1/2``, the
integrand times ``dy/d\xi`` being nearly constant in the log layer: on 24
intervals it is within ``3 \times 10^{-4}`` of 2000's from ``y^+ = 0.1`` to
``10^6``, where intervals in fractions of the distance were 40% off at
``10^5``. Kader's law [Kader1981](@cite) gives the temperature,

```math
T^+ = Pr\, y^+ e^{-\Gamma} + \left( 2.12 \ln(1 + y^+) + \beta(Pr) \right) e^{-1/\Gamma}, \quad
\Gamma = \frac{0.01 (Pr\, y^+)^4}{1 + 5 Pr^3 y^+}, \quad
\beta = (3.85 Pr^{1/3} - 1.3)^2 + 2.12 \ln Pr,
```

``T^+ = (T_w - T)\, \rho c_p u_\tau / q_w``.

Given the velocity ``U`` parallel to the wall at the distance ``y``, the
friction velocity solves ``u^+ y^+ = U y / \nu``, increasing in either: by
Newton's method from the root's convex side for Spalding's law, and for the
laws explicit in ``y^+`` by Newton's step kept inside the bracket
``[\sqrt{Re_y}/2, \max(Re_y, 2\sqrt{Re_y})]`` by bisection, each to round-off
under a fixed cap on the iterations, so a device runs it. Against Lee and
Moser's mean profile at ``Re_\tau = 5186`` from ``y^+ = 0.1`` to a fifth of the
half height, the mixing-length law is within 1.3%, Spalding's 3.0% and
Reichardt's 4.1%; the log law in two layers is 24% off in the buffer layer.

## The wall in each space

At each face of a modelled wall the velocity parallel to the wall, relative to
the wall's own, ``U_t``, is the cell beside it's, at the distance ``y``, half the
face's `gradientDistance`: the cell's centre's distance on every mesh and a cut
cell's wall distance. The law gives ``u_\tau``.

In the compressible spaces the wall states its faces' transport flux: the
momentum ``\rho u_\tau^2`` along the velocity parallel to the wall, the work of
the wall's motion, and at a wall holding its temperature the heat into the flow

```math
q_w = k \frac{T_w - T}{y} \cdot \frac{Pr\, y^+}{T^+},
```

whose second factor is one in the viscous sublayer, where both shear and heat
are the resolved wall's. Under PISO the wall states its faces' viscosity in the
momentum operators,

```math
\mu_{\text{eff}} = \frac{\rho u_\tau^2\, y}{U_t},
```

from the step's start, so the two-point viscous flux across the mirror ghost,
``\mu_{\text{eff}}\, U_t / y``, is the law's shear and the law is implicit, as
OpenFOAM's `nutUSpaldingWallFunction` sets it; a buoyancy model's temperature
diffuses across a wall holding one at ``\rho u_\tau y / T^+``. The operators'
diffusivity is then one per face whether or not a subgrid model makes it so.
`surfaceLoads` reads the law's shear in both spaces.

## The equilibrium layer

Kawai and Larsson's model [KawaiLarsson2012](@cite) [Larsson2016](@cite),
`EquilibriumWall`, solves the thin-boundary-layer equations of a layer in
equilibrium between the wall and the cell, which integrate once to a stress
and an energy flux constant across it:

```math
(\mu + \mu_t) \frac{dU}{dy} = \tau_w, \qquad
-\left(k + \frac{c_p \mu_t}{Pr_t}\right) \frac{dT}{dy} - (\mu + \mu_t)\, U \frac{dU}{dy} = q_w,
\qquad \mu_t = \kappa y \sqrt{\rho \tau_w}\, D(y^*),
```

``y^* = y \sqrt{\rho \tau_w} / \mu`` in semi-local units. In the compressible
spaces each point's density is the gas's at the cell's pressure and its own
temperature, and its viscosity and conductivity the fluid's laws there, so the
shear and heat flux follow a varying density and the heat the layer's
dissipation makes. On the mixing-length law's points, fixed in the wall units
of a first estimate, each pass takes the points' properties from their
temperatures, solves the stress for ``\sqrt{\tau_w}`` by Newton's method,
integrates the velocity, and from the energy flux takes ``q_w`` at a wall
holding its temperature, or the wall's temperature at an adiabatic one, and
the new temperatures; the passes run until the temperatures no longer change,
two at low speed and ten for a cooled wall at 300 m/s. The model keeps no state
between steps. Because the quadrature telescopes, at ``Pr = Pr_t = 1`` its heat
flux is the Reynolds analogy's, ``q_w = \tau_w (c_p (T_w - T) - U^2/2) / U``, to
round-off whatever the density and viscosity do, and an adiabatic wall
recovers ``U^2 / 2 c_p`` exactly. Under PISO, at a constant density, it is the
mixing-length law's wall function.

## A recycled inflow

A spatially developing boundary layer makes its own turbulent inflow by Lund,
Wu and Squires' method [LundWuSquires1998](@cite), `Recycling`. The plane of
cells at a station downstream has its mean ``\overline{U}(y)``, across the span
and over time by a weight decaying over a stated time scale, and its
fluctuations ``u'`` about it. With ``\gamma = u_{\tau,\text{in}} /
u_{\tau,\text{rec}}``, the law of the wall carries the inner part at the same
``y^+`` and the defect law the outer at the same ``\eta = y/\delta``:

```math
U^{\text{inner}}_{\text{in}}(y) = \gamma\, \overline{U}_{\text{rec}}(\gamma y), \qquad
U^{\text{outer}}_{\text{in}}(y) = \gamma\, \overline{U}_{\text{rec}}(\eta \delta_{\text{rec}}) + (1 - \gamma) U_\infty,
```

the fluctuations times ``\gamma`` at the same positions, the other velocity
components' means unscaled, blended by their weight

```math
W(\eta) = \frac12 \left( 1 + \frac{\tanh\bigl(\alpha (\eta - b) / ((1 - 2b)\eta + b)\bigr)}{\tanh \alpha} \right),
\qquad \alpha = 4,\ b = 0.2,
```

one past the thickness. ``\gamma = (\theta_{\text{rec}} / \theta_{\text{in}})^{1/8}``
from the momentum thicknesses, the power law ``C_f \propto Re_x^{-1/5}``, solved
with the inflow's own mean, so no viscosity enters. With a stated free stream
``U_\infty`` the plane's velocities, its mean and its fluctuations, are first
scaled by ``U_\infty`` over the plane's mean at its top, as Lund, Wu and
Squires scale each station by its own free stream, so the inflow's free
stream stays ``U_\infty``. Unscaled, a free stream that the layer's
displacement speeds up between the inflow and the plane comes back in and
grows pass by pass: in the compressible layer at Mach 0.3 under a
non-reflecting top it rose 3% to 6% by ``t = 250`` until the plane was no
boundary layer. Without a stated free stream the plane's own is recycled. A compressible flow's
temperature and pressure are carried to the same positions unscaled, and its
fluctuations are taken about the plane's mean across the span at the instant
rather than over time: a sound wave of the box, uniform across the span,
then does not reach the inflow. Taken about the mean over time, at Mach 0.3
the recycled velocity fed such a wave back to the inflow in phase, and a
pressure mode of the whole box grew from 0.5% to 5% of the free stream's
pressure until the layer failed; the incompressible flow has no sound and
keeps the mean over time. Every
rank gathers the plane, one collective a step, and forms the inflow alike, so
a decomposed run is the serial one bit for bit; the mean is written beside a
restart and read back with it.

## What it measured

- **The channel** (`channel_wallmodel_3D.jl`): under PISO at ``Re_\tau`` 395 to
  5200 on a uniform box whose first cell's centre is near ``y^+ = 50`` (100 at
  5200), against Moser, Kim and Mansour [MoserKimMansour1999](@cite) and Lee
  and Moser. With WALE's model the bulk velocity is within 2.7% of the DNS's
  from ``Re_\tau = 1000`` to 5200 and the mean profile within 4.3%; without a
  model it is 4% slow at 1000 and 13% at 5200, the outer layer's flow too slow
  with nothing to take the energy at the mesh's scale. The first cell's ``U^+``
  is within 2% of the DNS's in every row, so the law matched there leaves
  little log-layer mismatch, and the two wall models agree within 1.5%. At
  ``Re_\tau = 395`` eight cells across are too few, 16% to 17% fast. Coleman, Kim and Moser's channel at Mach 1.5 between walls
  holding their temperature [ColemanKimMoser1995](@cite), the force theirs, on
  eight cells across with an `EquilibriumWall`: ``Re_\tau`` 217 against 222,
  ``B_q`` ``-0.051`` against ``-0.049``, ``T_c / T_w`` 1.387 against 1.378 and
  ``\rho_w / \rho_b`` 1.383 against 1.355.
- **The boundary layer** (`boundary_layer_3D.jl`): at ``Re_\delta = 20000``,
  ``Re_\theta`` 2092 to 2407, under PISO on 96 x 32 x 24 the momentum integral
  holds, ``d\theta/dx`` 0.9% from ``C_f/2``; the mean profile is within 4.4% of
  the log law; the skin friction is 13% to 15% above Coles and Fernholz's
  relation, ``C_f = 2 (\ln(Re_\theta)/0.384 + 4.127)^{-2}``, and the shape factor
  1.25: the log-layer mismatch of a law matched at the first cell, whose
  velocity the outer flow's LES makes too fast [KawaiLarsson2012](@cite). On
  a span twice as fine it grows, 18% to 22%; on 192 x 64 x 48, twice as fine
  along the stream and across the layer, twenty cells across it, it is gone,
  the skin friction from 1.9% above to 0.6% below Coles and Fernholz's at
  ``Re_\theta`` 2494 to 2755, the momentum integral to 1.6% and the shape
  factor 1.37. At Mach 2, through van Driest's second transformation, the skin
  friction is 11% to 12% below Coles and Fernholz's and the momentum integral
  holds to 5.7%. At Mach 0.3 on the same mesh the skin friction is 27% to 28%
  below Coles and Fernholz's, the momentum integral holding to 6.3%; raising
  HLLC-LM's Mach limit to 0.5 or 1 under non-reflecting openings at the top
  and the exit brings it to 22% and 27% below, but the momentum integral there
  is about 20% off. Why the skin friction is low at Mach 0.3 is not yet known.
