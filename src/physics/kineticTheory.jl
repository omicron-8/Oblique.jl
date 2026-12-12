# A gas's transport properties from the kinetic theory of gases [Kee1986]:
# Monchick and Mason's collision integrals, each species' viscosity and
# conductivity and each pair's binary diffusion by Chapman and Enskog's theory,
# fitted in ln T as Cantera fits them, and the mixture rules that combine them.

# Monchick and Mason's reduced collision integral Omega(2,2)* and the ratio
# A* = Omega(2,2)* / Omega(1,1)* [MonchickMason1961], at the reduced
# temperatures T* = k T / epsilon of the rows and the reduced dipole moments
# delta* of the columns, as Cantera tabulates them.
const MM_DELTA = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 2.5]

const MM_TSTAR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                  1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0,
                  5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0,
                  18.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 75.0, 100.0]

const MM_OMEGA22 = [
  4.1005   4.266   4.833   5.742   6.729   8.624   10.34   11.89
  3.2626   3.305   3.516   3.914   4.433   5.57    6.637   7.618
  2.8399   2.836   2.936   3.168   3.511   4.329   5.126   5.874
  2.531    2.522   2.586   2.749   3.004   3.64    4.282   4.895
  2.2837   2.277   2.329   2.46    2.665   3.187   3.727   4.249
  2.0838   2.081   2.13    2.243   2.417   2.862   3.329   3.786
  1.922    1.924   1.97    2.072   2.225   2.614   3.028   3.435
  1.7902   1.795   1.84    1.934   2.07    2.417   2.788   3.156
  1.6823   1.689   1.733   1.82    1.944   2.258   2.596   2.933
  1.5929   1.601   1.644   1.725   1.838   2.124   2.435   2.746
  1.4551   1.465   1.504   1.574   1.67    1.913   2.181   2.451
  1.3551   1.365   1.4     1.461   1.544   1.754   1.989   2.228
  1.28     1.289   1.321   1.374   1.447   1.63    1.838   2.053
  1.2219   1.231   1.259   1.306   1.37    1.532   1.718   1.912
  1.1757   1.184   1.209   1.251   1.307   1.451   1.618   1.795
  1.0933   1.1     1.119   1.15    1.193   1.304   1.435   1.578
  1.0388   1.044   1.059   1.083   1.117   1.204   1.31    1.428
  0.99963  1.004   1.016   1.035   1.062   1.133   1.22    1.319
  0.96988  0.9732  0.983   0.9991  1.021   1.079   1.153   1.236
  0.92676  0.9291  0.936   0.9473  0.9628  1.005   1.058   1.121
  0.89616  0.8979  0.903   0.9114  0.923   0.9545  0.9955  1.044
  0.87272  0.8741  0.878   0.8845  0.8935  0.9181  0.9505  0.9893
  0.85379  0.8549  0.858   0.8632  0.8703  0.8901  0.9164  0.9482
  0.83795  0.8388  0.8414  0.8456  0.8515  0.8678  0.8895  0.916
  0.82435  0.8251  0.8273  0.8308  0.8356  0.8493  0.8676  0.8901
  0.80184  0.8024  0.8039  0.8065  0.8101  0.8201  0.8337  0.8504
  0.78363  0.784   0.7852  0.7872  0.7899  0.7976  0.8081  0.8212
  0.76834  0.7687  0.7696  0.7712  0.7733  0.7794  0.7878  0.7983
  0.75518  0.7554  0.7562  0.7575  0.7592  0.7642  0.7711  0.7797
  0.74364  0.7438  0.7445  0.7455  0.747   0.7512  0.7569  0.7642
  0.71982  0.72    0.7204  0.7211  0.7221  0.725   0.7289  0.7339
  0.70097  0.7011  0.7014  0.7019  0.7026  0.7047  0.7076  0.7112
  0.68545  0.6855  0.6858  0.6861  0.6867  0.6883  0.6905  0.6932
  0.67232  0.6724  0.6726  0.6728  0.6733  0.6743  0.6762  0.6784
  0.65099  0.651   0.6512  0.6513  0.6516  0.6524  0.6534  0.6546
  0.61397  0.6141  0.6143  0.6145  0.6147  0.6148  0.6148  0.6147
  0.5887   0.5889  0.5894  0.59    0.5903  0.5901  0.5895  0.5885]

const MM_ASTAR = [
  1.0231  1.0660  1.0380  1.0400  1.0430  1.0500  1.0520  1.0510
  1.0424  1.0450  1.0480  1.0520  1.0560  1.0650  1.0660  1.0640
  1.0719  1.0670  1.0600  1.0550  1.0580  1.0680  1.0710  1.0710
  1.0936  1.0870  1.0770  1.0690  1.0680  1.0750  1.0780  1.0780
  1.1053  1.0980  1.0880  1.0800  1.0780  1.0820  1.0840  1.0840
  1.1104  1.1040  1.0960  1.0890  1.0860  1.0890  1.0900  1.0900
  1.1114  1.1070  1.1000  1.0950  1.0930  1.0950  1.0960  1.0950
  1.1104  1.1070  1.1020  1.0990  1.0980  1.1000  1.1000  1.0990
  1.1086  1.1060  1.1020  1.1010  1.1010  1.1050  1.1050  1.1040
  1.1063  1.1040  1.1030  1.1030  1.1040  1.1080  1.1090  1.1080
  1.1020  1.1020  1.1030  1.1050  1.1070  1.1120  1.1150  1.1150
  1.0985  1.0990  1.1010  1.1040  1.1080  1.1150  1.1190  1.1200
  1.0960  1.0960  1.0990  1.1030  1.1080  1.1160  1.1210  1.1240
  1.0943  1.0950  1.0990  1.1020  1.1080  1.1170  1.1230  1.1260
  1.0934  1.0940  1.0970  1.1020  1.1070  1.1160  1.1230  1.1280
  1.0926  1.0940  1.0970  1.0990  1.1050  1.1150  1.1230  1.1300
  1.0934  1.0950  1.0970  1.0990  1.1040  1.1130  1.1220  1.1290
  1.0948  1.0960  1.0980  1.1000  1.1030  1.1120  1.1190  1.1270
  1.0965  1.0970  1.0990  1.1010  1.1040  1.1100  1.1180  1.1260
  1.0997  1.1000  1.1010  1.1020  1.1050  1.1100  1.1160  1.1230
  1.1025  1.1030  1.1040  1.1050  1.1060  1.1100  1.1150  1.1210
  1.1050  1.1050  1.1060  1.1070  1.1080  1.1110  1.1150  1.1200
  1.1072  1.1070  1.1080  1.1080  1.1090  1.1120  1.1150  1.1190
  1.1091  1.1090  1.1090  1.1100  1.1110  1.1130  1.1150  1.1190
  1.1107  1.1110  1.1110  1.1110  1.1120  1.1140  1.1160  1.1190
  1.1133  1.1140  1.1130  1.1140  1.1140  1.1150  1.1170  1.1190
  1.1154  1.1150  1.1160  1.1160  1.1160  1.1170  1.1180  1.1200
  1.1172  1.1170  1.1170  1.1180  1.1180  1.1180  1.1190  1.1200
  1.1186  1.1190  1.1190  1.1190  1.1190  1.1190  1.1200  1.1210
  1.1199  1.1200  1.1200  1.1200  1.1200  1.1210  1.1210  1.1220
  1.1223  1.1220  1.1220  1.1220  1.1220  1.1230  1.1230  1.1240
  1.1243  1.1240  1.1240  1.1240  1.1240  1.1240  1.1250  1.1250
  1.1259  1.1260  1.1260  1.1260  1.1260  1.1260  1.1260  1.1260
  1.1273  1.1270  1.1270  1.1270  1.1270  1.1270  1.1270  1.1280
  1.1297  1.1300  1.1300  1.1300  1.1300  1.1300  1.1300  1.1290
  1.1339  1.1340  1.1340  1.1350  1.1350  1.1340  1.1340  1.1320
  1.1364  1.1370  1.1370  1.1380  1.1390  1.1380  1.1370  1.1350]

# B* = (5 Omega(1,2)* - 4 Omega(1,3)*) / Omega(1,1)* and C* = Omega(1,2)* /
# Omega(1,1)* [MonchickMason1961], which the thermal diffusion ratios read,
# on the rows and columns of A*'s, as Cantera tabulates them.
const MM_BSTAR = [
  1.1960  1.216  1.237  1.269  1.285  1.290  1.297  1.294
  1.2451  1.257  1.340  1.389  1.366  1.327  1.314  1.278
  1.2900  1.294  1.272  1.258  1.262  1.282  1.290  1.299
  1.2986  1.291  1.284  1.278  1.277  1.288  1.294  1.297
  1.2865  1.281  1.276  1.272  1.277  1.286  1.292  1.298
  1.2665  1.264  1.261  1.263  1.269  1.284  1.292  1.298
  1.2455  1.244  1.248  1.255  1.262  1.278  1.289  1.296
  1.2253  1.225  1.234  1.240  1.252  1.271  1.284  1.295
  1.2078  1.210  1.216  1.227  1.242  1.264  1.281  1.292
  1.1919  1.192  1.205  1.216  1.230  1.256  1.273  1.287
  1.1678  1.172  1.181  1.195  1.209  1.237  1.261  1.277
  1.1496  1.155  1.161  1.174  1.189  1.221  1.246  1.266
  1.1366  1.141  1.147  1.159  1.174  1.202  1.231  1.256
  1.1270  1.130  1.138  1.148  1.162  1.191  1.218  1.242
  1.1197  1.122  1.129  1.140  1.149  1.178  1.205  1.231
  1.1080  1.110  1.116  1.122  1.132  1.154  1.180  1.205
  1.1016  1.103  1.107  1.112  1.120  1.138  1.160  1.183
  1.0980  1.099  1.102  1.106  1.112  1.127  1.145  1.165
  1.0958  1.097  1.099  1.102  1.107  1.119  1.135  1.153
  1.0935  1.094  1.095  1.097  1.100  1.109  1.120  1.134
  1.0925  1.092  1.094  1.095  1.098  1.104  1.112  1.122
  1.0922  1.092  1.093  1.094  1.096  1.100  1.106  1.115
  1.0922  1.092  1.093  1.093  1.095  1.098  1.103  1.110
  1.0923  1.092  1.093  1.093  1.094  1.097  1.101  1.106
  1.0923  1.092  1.092  1.093  1.094  1.096  1.099  1.103
  1.0927  1.093  1.093  1.093  1.094  1.095  1.098  1.101
  1.0930  1.093  1.093  1.093  1.094  1.094  1.096  1.099
  1.0933  1.094  1.093  1.094  1.094  1.095  1.096  1.098
  1.0937  1.093  1.094  1.094  1.094  1.094  1.096  1.097
  1.0939  1.094  1.094  1.094  1.094  1.095  1.095  1.097
  1.0943  1.094  1.094  1.094  1.095  1.095  1.096  1.096
  1.0944  1.095  1.094  1.094  1.094  1.095  1.095  1.096
  1.0944  1.094  1.095  1.094  1.094  1.095  1.096  1.096
  1.0943  1.095  1.094  1.094  1.095  1.095  1.095  1.095
  1.0941  1.094  1.094  1.094  1.094  1.094  1.094  1.096
  1.0947  1.095  1.094  1.094  1.093  1.093  1.094  1.095
  1.0957  1.095  1.094  1.093  1.092  1.093  1.093  1.094]

const MM_CSTAR = [
  0.88575  0.8988  0.8378  0.8029  0.7876  0.7805  0.7799  0.7801
  0.87268  0.8692  0.8647  0.8479  0.8237  0.7975  0.7881  0.7784
  0.85182  0.8525  0.8366  0.8198  0.8054  0.7903  0.7839  0.782
  0.83542  0.8362  0.8306  0.8196  0.8076  0.7918  0.7842  0.7806
  0.82629  0.8278  0.8252  0.8169  0.8074  0.7916  0.7838  0.7802
  0.82299  0.8249  0.823  0.8165  0.8072  0.7922  0.7839  0.7798
  0.82357  0.8257  0.8241  0.8178  0.8084  0.7927  0.7839  0.7794
  0.82657  0.828  0.8264  0.8199  0.8107  0.7939  0.7842  0.7796
  0.8311  0.8234  0.8295  0.8228  0.8136  0.796  0.7854  0.7798
  0.8363  0.8366  0.8342  0.8267  0.8168  0.7986  0.7864  0.7805
  0.84762  0.8474  0.8438  0.8358  0.825  0.8041  0.7904  0.7822
  0.85846  0.8583  0.853  0.8444  0.8336  0.8118  0.7957  0.7854
  0.8684  0.8674  0.8619  0.8531  0.8423  0.8186  0.8011  0.7898
  0.87713  0.8755  0.8709  0.8616  0.8504  0.8265  0.8072  0.7939
  0.88479  0.8831  0.8779  0.8695  0.8578  0.8338  0.8133  0.799
  0.89972  0.8986  0.8936  0.8846  0.8742  0.8504  0.8294  0.8125
  0.91028  0.9089  0.9043  0.8967  0.8869  0.8649  0.8438  0.8253
  0.91793  0.9166  0.9125  0.9058  0.897  0.8768  0.8557  0.8372
  0.92371  0.9226  0.9189  0.9128  0.905  0.8861  0.8664  0.8484
  0.93135  0.9304  0.9274  0.9226  0.9164  0.9006  0.8833  0.8662
  0.93607  0.9353  0.9329  0.9291  0.924  0.9109  0.8958  0.8802
  0.93927  0.9387  0.9366  0.9334  0.9292  0.9162  0.905  0.8911
  0.94149  0.9409  0.9393  0.9366  0.9331  0.9236  0.9122  0.8997
  0.94306  0.9426  0.9412  0.9388  0.9357  0.9276  0.9175  0.9065
  0.94419  0.9437  0.9425  0.9406  0.938  0.9308  0.9219  0.9119
  0.94571  0.9455  0.9445  0.943  0.9409  0.9353  0.9283  0.9201
  0.94662  0.9464  0.9456  0.9444  0.9428  0.9382  0.9325  0.9258
  0.94723  0.9471  0.9464  0.9455  0.9442  0.9405  0.9355  0.9298
  0.94764  0.9474  0.9469  0.9462  0.945  0.9418  0.9378  0.9328
  0.9479  0.9478  0.9474  0.9465  0.9457  0.943  0.9394  0.9352
  0.94827  0.9481  0.948  0.9472  0.9467  0.9447  0.9422  0.9391
  0.94842  0.9484  0.9481  0.9478  0.9472  0.9458  0.9437  0.9415
  0.94852  0.9484  0.9483  0.948  0.9475  0.9465  0.9449  0.943
  0.94861  0.9487  0.9484  0.9481  0.9479  0.9468  0.9455  0.943
  0.94872  0.9486  0.9486  0.9483  0.9482  0.9475  0.9464  0.9452
  0.94881  0.9488  0.9489  0.949  0.9487  0.9482  0.9476  0.9468
  0.94863  0.9487  0.9489  0.9491  0.9493  0.9491  0.9483  0.9476]

# A least-squares polynomial of the given degree through the points (x, y),
# its coefficients from the constant up, each point weighted by the square
# root of its weight w, or all alike where w is nothing, as Cantera fits one.
function polynomialFit(x, y, degree; w = nothing)
  A = [xi^p for xi in x, p = 0 : degree]
  b = copy(y)
  if w !== nothing
    s = sqrt.(w)
    A = s .* A
    b = s .* b
  end
  return qr(A, ColumnNorm()) \ b
end

# Cantera's interpolation through three points.
function quadraticThrough(x0, x, y)
  dx21 = x[2] - x[1]
  dx32 = x[3] - x[2]
  dx31 = dx21 + dx32
  dy32 = y[3] - y[2]
  dy21 = y[2] - y[1]
  a = (dx21 * dy32 - dy21 * dx32) / (dx21 * dx31 * dx32)
  return a * (x0 - x[1]) * (x0 - x[2]) + (dy21 / dx21) * (x0 - x[2]) + y[2]
end

# Each row of a table fitted in delta* at degree 6 through its eight columns,
# which a polar pair's reduced dipole moment reads between them.
const MM_LOG_TSTAR = log.(MM_TSTAR)
const MM_OMEGA22_DELTA = [polynomialFit(MM_DELTA, MM_OMEGA22[i, :], 6) for i in eachindex(MM_TSTAR)]
const MM_ASTAR_DELTA   = [polynomialFit(MM_DELTA, MM_ASTAR[i, :], 6) for i in eachindex(MM_TSTAR)]
const MM_BSTAR_DELTA   = [polynomialFit(MM_DELTA, MM_BSTAR[i, :], 6) for i in eachindex(MM_TSTAR)]
const MM_CSTAR_DELTA   = [polynomialFit(MM_DELTA, MM_CSTAR[i, :], 6) for i in eachindex(MM_TSTAR)]

@inline sixth(x, c) = ((((((c[7] * x + c[6]) * x + c[5]) * x + c[4]) * x + c[3]) * x + c[2]) * x + c[1])

# A table's value at T* and delta*: the three rows about T*, each at delta*,
# interpolated in ln T* as Cantera interpolates them.
function collisionIntegral(table, fits, tstar, deltastar)
  n = length(MM_TSTAR)
  i = findfirst(t -> tstar < t, MM_TSTAR)
  i = i === nothing ? n + 1 : i
  i1 = max(i - 1, 1)
  if i1 + 2 > n - 1
    i1 = n - 3
  end
  values = ntuple(r -> deltastar == 0 ? table[i1 + r - 1, 1] : sixth(deltastar, fits[i1 + r - 1]), 3)
  return quadraticThrough(log(tstar), MM_LOG_TSTAR[i1:i1 + 2], values)
end

omega22(tstar, deltastar) = collisionIntegral(MM_OMEGA22, MM_OMEGA22_DELTA, tstar, deltastar)
astar(tstar, deltastar)   = collisionIntegral(MM_ASTAR, MM_ASTAR_DELTA, tstar, deltastar)
omega11(tstar, deltastar) = omega22(tstar, deltastar) / astar(tstar, deltastar)

# A pair's collision parameters: its reduced mass in kg, its collision diameter
# and well depth, the means of the two species' corrected where one is polar
# and the other not, and its reduced dipole moment, as Cantera's
# 'setupCollisionParameters' forms them.
function pairParameters(a::SpeciesTransport, b::SpeciesTransport, Wa, Wb)
  reduced = Wa * Wb / (AVOGADRO * (Wa + Wb))
  diameter = 0.5 * (a.diameter + b.diameter)
  depth    = sqrt(a.wellDepth * b.wellDepth)
  dipole   = sqrt(a.dipole * b.dipole)
  delta    = 0.5 * dipole * dipole / (4 * pi * VACUUM_PERMITTIVITY * depth * diameter^3)
  fEps, fSigma = 1.0, 1.0
  if (a.dipole > 0) != (b.dipole > 0)
    p, q = a.dipole > 0 ? (a, b) : (b, a)
    alphaStar = q.polarizability / q.diameter^3
    muStar    = p.dipole / sqrt(4 * pi * VACUUM_PERMITTIVITY * p.diameter^3 * p.wellDepth)
    xi        = 1.0 + 0.25 * alphaStar * muStar * muStar * sqrt(p.wellDepth / q.wellDepth)
    fSigma, fEps = xi^(-1.0 / 6.0), xi * xi
  end
  return (reduced = reduced, diameter = diameter * fSigma, wellDepth = depth * fEps, delta = delta)
end

"""
    CanteraFits()

Cantera's fits of each species' transport properties [Cantera](@cite): of
degree 4 in `ln T`, weighted, of `sqrt(mu / sqrt(T))`, of `lambda / sqrt(T)`
and of a pair's `D p / T^(3/2)`. The default of [`TransportFits`](@ref).
"""
struct CanteraFits end

"""
    ChemkinFits()

Chemkin's fits of each species' transport properties [Kee1986](@cite), as
Cantera's Chemkin mode makes them: of degree 3 in `ln T` of `ln mu`,
`ln lambda` and a pair's `ln (D p)`.
"""
struct ChemkinFits end

const TransportFitForm = Union{CanteraFits,ChemkinFits}

fitDegree(::CanteraFits) = 4
fitDegree(::ChemkinFits) = 3

"""
    TransportFits(mech; form = CanteraFits())

The transport properties of `mech`'s species from their molecular parameters
([`SpeciesTransport`](@ref)): each species' viscosity and conductivity and
each pair's binary diffusion by Chapman and Enskog's theory with Monchick and
Mason's collision integrals [MonchickMason1961](@cite), the conductivity's
rotational and vibrational parts after Kee et al. [Kee2003](@cite), fitted
in `ln T` at 50 temperatures over the range every species' thermodynamics
covers, as Cantera fits them [Cantera](@cite); `form` is [`CanteraFits`](@ref)
or [`ChemkinFits`](@ref). A mixture's properties follow by Wilke's rule for
the viscosity [Wilke1950](@cite), Mathur, Tondon and Saxena's for the
conductivity [Mathur1967](@cite) and each species' mixture-averaged
diffusivity. A mechanism with a species whose file states no molecular
parameters is refused, naming it.
"""
struct TransportFits{N,F,V<:AbstractVector,M<:AbstractMatrix,A<:AbstractArray}
  form         :: F
  range        :: Tuple{Float64,Float64}   # the fits' temperatures, K
  molarMass    :: V      # kg/mol
  viscosity    :: M      # (degree + 1, species)
  conductivity :: M      # (degree + 1, species)
  diffusion    :: A      # (degree + 1, species, species), symmetric
  wilkeQ       :: M      # [j, k]: (W_j / W_k)^(1/4) for j <= k, (W_k / W_j)^(1/4) for j > k
  wilkeS       :: M      # [j, k]: 1 / sqrt(8 (1 + W_k / W_j)) for j <= k, with j and k swapped beyond
  wilkeR       :: M      # [j, k]: W_j / W_k for j > k
  signature    :: UInt32 # a CRC32 of the species, their masses and the fits
end

launchConverted!(TransportFits)

function TransportFits(mech::Mechanism; form::TransportFitForm = CanteraFits())
  for (k, t) in enumerate(mech.transport)
    t === nothing && error("TransportFits: the species ", mech.species[k], " of ", mech.name,
                           " has no transport data; read its mechanism with them")
  end
  tr = Vector{SpeciesTransport}(mech.transport)
  W  = mech.molarMass
  N  = length(W)
  Tmin = maximum(p.ranges[1] for p in mech.thermo)
  Tmax = minimum(p.ranges[end] for p in mech.thermo)
  np = 50
  dt = (Tmax - Tmin) / (np - 1)
  ts = [Tmin + dt * n for n = 0 : np - 1]
  x  = log.(ts)
  degree = fitDegree(form)
  visc = zeros(degree + 1, N)
  cond = zeros(degree + 1, N)
  for k = 1 : N
    v, c = speciesSamples(tr[k], W[k], mech.thermo[k], ts)
    visc[:, k] = fitSamples(form, x, v, :viscosity, ts)
    cond[:, k] = fitSamples(form, x, c, :conductivity, ts)
  end
  diff = zeros(degree + 1, N, N)
  for k = 1 : N, j = k : N
    pair = pairParameters(tr[j], tr[k], W[j], W[k])
    d = [3.0 / 16.0 * sqrt(2.0 * pi / pair.reduced) * (BOLTZMANN * t)^1.5 /
         (pi * pair.diameter * pair.diameter * omega11(BOLTZMANN * t / pair.wellDepth, pair.delta))
         for t in ts]
    diff[:, k, j] = fitSamples(form, x, d, :diffusion, ts)
    diff[:, j, k] = diff[:, k, j]
  end
  # Each pair's factors, Cantera's for the species of the larger index a and
  # the smaller b, down column a for the rows b <= a and down column b for
  # the row a > b, so a species' sum reads its column.
  Q = zeros(N, N); S = zeros(N, N); R = zeros(N, N)
  for b = 1 : N, a = b : N
    q = sqrt(sqrt(W[b] / W[a]))
    s = 1.0 / (sqrt(8.0) * sqrt(1.0 + W[a] / W[b]))
    Q[b, a], S[b, a] = q, s
    Q[a, b], S[a, b] = q, s
    R[a, b] = W[a] / W[b]
  end
  crc = crc32Of(UInt32(0), join(mech.species, " "))
  for a in (W, visc, cond, diff)
    crc = crc32Of(crc, a)
  end
  return TransportFits{N,typeof(form),Vector{Float64},Matrix{Float64},Array{Float64,3}}(
    form, (Tmin, Tmax), copy(W), visc, cond, diff, Q, S, R, crc)
end

# A restart names the fits by their form, their species' count and their CRC32.
stableName(f::TransportFits{N,F}) where {N,F} =
  "TransportFits{$N,$(nameof(F)),crc $(string(f.signature, base = 16, pad = 8))}"

# A species' viscosity and conductivity at the temperatures ts, as Cantera's
# 'fitProperties' forms them: the viscosity from Omega(2,2)*, and the
# conductivity's translational, rotational and vibrational parts from its
# self-diffusion and heat capacity, its rotational relaxation number scaled
# from 298 K by Parker's expression [Kee2003].
function speciesSamples(t::SpeciesTransport, W, thermo::NASAPolynomials, ts)
  R = MOLAR_GAS_CONSTANT
  sigma = t.diameter
  delta = 0.5 * t.dipole * t.dipole / (4 * pi * VACUUM_PERMITTIVITY * t.wellDepth * sigma^3)
  reduced = W * W / (AVOGADRO * (W + W))
  crot = (0.0, 1.0, 1.5)[t.geometry + 1]
  parker(ts) = 1.0 + pi^1.5 / sqrt(ts) * (0.5 + 1.0 / ts) + (0.25 * pi * pi + 2) / ts
  fz298 = parker(BOLTZMANN * 298.0 / t.wellDepth)
  visc = similar(ts)
  cond = similar(ts)
  for (n, T) in enumerate(ts)
    cpR   = reducedCp(view(thermo.coefficients, :, fitInterval(thermo, T)), T)
    tstar = BOLTZMANN * T / t.wellDepth
    om22  = omega22(tstar, delta)
    om11  = omega11(tstar, delta)
    self  = 3.0 / 16.0 * sqrt(2.0 * pi / reduced) * (BOLTZMANN * T)^1.5 / (pi * sigma * sigma * om11)
    mu    = 5.0 / 16.0 * sqrt(pi * W * BOLTZMANN * T / AVOGADRO) / (om22 * pi * sigma * sigma)
    fint  = W / (R * T) * self / mu
    A     = 2.5 - fint
    B     = t.rotationalRelaxation * fz298 / parker(tstar) + 2.0 / pi * (5.0 / 3.0 * crot + fint)
    c1    = 2.0 / pi * A / B
    cvint = cpR - 2.5 - crot
    frot  = fint * (1.0 + c1)
    ftr   = 2.5 * (1.0 - c1 * crot / 1.5)
    visc[n] = mu
    cond[n] = (mu / W) * R * (ftr * 1.5 + frot * crot + fint * cvint)
  end
  return visc, cond
end

# A property's fit: Cantera's of the scaled property weighted by its inverse
# square, or Chemkin's of its logarithm.
function fitSamples(form::CanteraFits, x, values, what, ts)
  y = what === :viscosity    ? sqrt.(values ./ sqrt.(ts)) :
      what === :conductivity ? values ./ sqrt.(ts) : values ./ ts .^ 1.5
  return polynomialFit(x, y, 4; w = 1 ./ (y .* y))
end
fitSamples(form::ChemkinFits, x, values, what, ts) = polynomialFit(x, log.(values), 3)

withFloatType(::Type{T}, f::TransportFits{N,F}) where {T,N,F} =
  TransportFits{N,F,Vector{T},Matrix{T},Array{T,3}}(
    f.form, f.range, convert(Vector{T}, f.molarMass), convert(Matrix{T}, f.viscosity),
    convert(Matrix{T}, f.conductivity), convert(Array{T,3}, f.diffusion),
    convert(Matrix{T}, f.wilkeQ), convert(Matrix{T}, f.wilkeS), convert(Matrix{T}, f.wilkeR),
    f.signature)

function withStorage(like, f::TransportFits{N,F}) where {N,F}
  parts = map(a -> storeLike(like, a), (f.molarMass, f.viscosity, f.conductivity, f.diffusion,
                                        f.wilkeQ, f.wilkeS, f.wilkeR))
  return TransportFits{N,F,typeof(parts[1]),typeof(parts[2]),typeof(parts[4])}(f.form, f.range,
                                                                              parts..., f.signature)
end

# ---------------------------------------------------------------------------
# The thermal diffusion ratios of the light species.

"""
    ThermalDiffusionRatios(mech; form = CanteraFits())

Chemkin's mixture-averaged thermal diffusion ratios of `mech`'s light species,
those below 5 g/mol [Kee1986](@cite): species `k`'s ratio is
`Theta_k = sum_j theta_kj X_k X_j`, each pair's
`theta_kj = 15/2 (2A* + 5)(6C* - 5) / (A* (16A* - 12B* + 55)) (W_k - W_j)/(W_k + W_j)`
from its reduced collision integrals' ratios A*, B* and C* at its reduced
temperature [MonchickMason1961](@cite), each fitted in `ln T*` as Cantera fits
them [Cantera](@cite): of degree 8 over the tables' rows the mechanism's
temperatures reach, or under [`ChemkinFits`](@ref) of degree 6 over every
row at no dipole, as Cantera's Chemkin mode fits them. The Soret effect of
[`MixtureAveraged`](@ref) takes them. A mechanism with no light species, or
with a species whose file states no molecular parameters, is refused.
"""
struct ThermalDiffusionRatios{NL,F,V<:AbstractVector,M<:AbstractMatrix,A<:AbstractArray}
  form       :: F
  light      :: NTuple{NL,Int}
  molarMass  :: V        # kg/mol, every species'
  tstarScale :: M        # (light, species): k / eps_kj in 1/K, so T* = T times it
  massRatio  :: M        # (light, species): (W_k - W_j) / (W_k + W_j), none for j = k
  astar      :: A        # (degree + 1, light, species): A*'s fit in ln T*
  bstar      :: A
  cstar      :: A
  signature  :: UInt32   # a CRC32 of the species, their masses and the fits
end

launchConverted!(ThermalDiffusionRatios)

function ThermalDiffusionRatios(mech::Mechanism; form::TransportFitForm = CanteraFits())
  for (k, t) in enumerate(mech.transport)
    t === nothing && error("ThermalDiffusionRatios: the species ", mech.species[k], " of ", mech.name,
                           " has no transport data; read its mechanism with them")
  end
  tr = Vector{SpeciesTransport}(mech.transport)
  W  = mech.molarMass
  N  = length(W)
  light = Tuple(k for k = 1 : N if W[k] < 0.005)
  isempty(light) && error("ThermalDiffusionRatios: ", mech.name, " has no species lighter than ",
                          "5 g/mol, whose thermal diffusion Chemkin's ratios state.")
  # The reduced temperatures every pair reaches over the thermodynamics'
  # range, and the tables' rows that cover them, as Cantera's
  # 'MMCollisionInt::init' finds them; its Chemkin mode takes every row.
  Tmin = maximum(p.ranges[1] for p in mech.thermo)
  Tmax = minimum(p.ranges[end] for p in mech.thermo)
  tsmin, tsmax = Inf, 0.0
  for i = 1 : N, j = i : N
    depth = pairParameters(tr[i], tr[j], W[i], W[j]).wellDepth
    tsmin = min(tsmin, BOLTZMANN * Tmin / depth)
    tsmax = max(tsmax, BOLTZMANN * Tmax / depth)
  end
  if form isa ChemkinFits
    tsmin, tsmax = 0.101, 99.9
  end
  nmin, nmax = -1, -1
  for n = 0 : 36
    tsmin > MM_TSTAR[n + 1] && (nmin = n)
    tsmax > MM_TSTAR[n + 1] && (nmax = n + 1)
  end
  if nmin < 0 || nmin >= 36 || nmax < 0 || nmax > 36
    nmin, nmax = 0, 36
  end
  degree = form isa ChemkinFits ? 6 : 8
  NL = length(light)
  scale = zeros(NL, N); ratio = zeros(NL, N)
  A = zeros(degree + 1, NL, N); B = zeros(degree + 1, NL, N); C = zeros(degree + 1, NL, N)
  fits = Dict{Float64,NTuple{3,Vector{Float64}}}()
  for (l, k) in enumerate(light), j = 1 : N
    j == k && continue
    pair = pairParameters(tr[k], tr[j], W[k], W[j])
    deltastar = form isa ChemkinFits ? 0.0 : pair.delta
    a, b, c = get!(() -> starFits(deltastar, nmin, nmax, degree), fits, deltastar)
    scale[l, j] = BOLTZMANN / pair.wellDepth
    ratio[l, j] = (W[k] - W[j]) / (W[k] + W[j])
    A[:, l, j], B[:, l, j], C[:, l, j] = a, b, c
  end
  crc = crc32Of(UInt32(0), join(mech.species, " "))
  for a in (W, scale, ratio, A, B, C)
    crc = crc32Of(crc, a)
  end
  return ThermalDiffusionRatios{NL,typeof(form),Vector{Float64},Matrix{Float64},Array{Float64,3}}(
    form, light, copy(W), scale, ratio, A, B, C, crc)
end

# A*, B* and C* fitted in ln T* through the tables' rows nmin to nmax,
# counted from 0, each row at delta* by its fit in delta* or, at no dipole,
# its first column, as Cantera's 'MMCollisionInt::fit' fits them.
function starFits(deltastar, nmin, nmax, degree)
  rows = nmin + 1 : nmax + 1
  x = MM_LOG_TSTAR[rows]
  row(table, fits, i) = deltastar == 0 ? table[i, 1] : sixth(deltastar, fits[i])
  return (polynomialFit(x, [row(MM_ASTAR, MM_ASTAR_DELTA, i) for i in rows], degree),
          polynomialFit(x, [row(MM_BSTAR, MM_BSTAR_DELTA, i) for i in rows], degree),
          polynomialFit(x, [row(MM_CSTAR, MM_CSTAR_DELTA, i) for i in rows], degree))
end

stableName(r::ThermalDiffusionRatios{NL,F}) where {NL,F} =
  "ThermalDiffusionRatios{$NL,$(nameof(F)),crc $(string(r.signature, base = 16, pad = 8))}"

withFloatType(::Type{T}, r::ThermalDiffusionRatios{NL,F}) where {T,NL,F} =
  ThermalDiffusionRatios{NL,F,Vector{T},Matrix{T},Array{T,3}}(
    r.form, r.light, convert(Vector{T}, r.molarMass), convert(Matrix{T}, r.tstarScale),
    convert(Matrix{T}, r.massRatio), convert(Array{T,3}, r.astar), convert(Array{T,3}, r.bstar),
    convert(Array{T,3}, r.cstar), r.signature)

function withStorage(like, r::ThermalDiffusionRatios{NL,F}) where {NL,F}
  parts = map(a -> storeLike(like, a), (r.molarMass, r.tstarScale, r.massRatio, r.astar, r.bstar, r.cstar))
  return ThermalDiffusionRatios{NL,F,typeof(parts[1]),typeof(parts[2]),typeof(parts[4])}(
    r.form, r.light, parts..., r.signature)
end

# A fit in ln T* at x, by Horner's rule from its highest coefficient.
@inline function starValue(c, x, l, j)
  n = size(c, 1)
  v = c[n, l, j]
  for i = n - 1 : -1 : 1
    v = v * x + c[i, l, j]
  end
  return v
end

# Each light species' thermal diffusion ratio over its mole fraction at T,
# 'Theta_k / X_k = sum_j theta_kj X_j', which stays finite where the species
# is absent.
@inline function thermalDiffusionFactors(r::ThermalDiffusionRatios{NL}, T, X::SmallVec{N}) where {NL,N}
  F = eltype(r.molarMass)
  return SmallVec(Val(NL)) do l
    s = zero(F)
    for j = 1 : N
      m = r.massRatio[l, j]
      m == 0 && continue
      x = log(convert(F, T) * r.tstarScale[l, j])
      a = starValue(r.astar, x, l, j)
      b = starValue(r.bstar, x, l, j)
      c = starValue(r.cstar, x, l, j)
      s += F(15) / 2 * (2 * a + 5) * (6 * c - 5) / (a * (16 * a - 12 * b + 55)) * m * convert(F, X[j])
    end
    s
  end
end

# ---------------------------------------------------------------------------
# The properties at a state, pointwise. The powers of ln T as Cantera forms
# them, and a fit's value there.
@inline function logPowers(T)
  l = log(T)
  return (one(l), l, l * l, l * l * l, l * l * l * l)
end

@inline fitValue(::CanteraFits, c, P, i...) =
  c[1, i...] * P[1] + c[2, i...] * P[2] + c[3, i...] * P[3] + c[4, i...] * P[4] + c[5, i...] * P[5]
@inline fitValue(::ChemkinFits, c, P, i...) =
  exp(c[1, i...] * P[1] + c[2, i...] * P[2] + c[3, i...] * P[3] + c[4, i...] * P[4])

# Species k's viscosity in Pa s and its square root at T.
@inline function speciesViscosity(f::TransportFits{N,CanteraFits}, k, T, P) where {N}
  s = sqrt(sqrt(T)) * fitValue(f.form, f.viscosity, P, k)
  return s * s, s
end
@inline function speciesViscosity(f::TransportFits{N,ChemkinFits}, k, T, P) where {N}
  mu = fitValue(f.form, f.viscosity, P, k)
  return mu, sqrt(mu)
end

# Species k's conductivity in W/(m K), and a pair's binary diffusivity at unit
# pressure, D p in Pa m^2/s.
@inline speciesConductivity(f::TransportFits{N,CanteraFits}, k, T, P) where {N} =
  sqrt(T) * fitValue(f.form, f.conductivity, P, k)
@inline speciesConductivity(f::TransportFits{N,ChemkinFits}, k, T, P) where {N} =
  fitValue(f.form, f.conductivity, P, k)
@inline binaryDiffusion(f::TransportFits{N,CanteraFits}, k, j, T, P) where {N} =
  T * sqrt(T) * fitValue(f.form, f.diffusion, P, k, j)
@inline binaryDiffusion(f::TransportFits{N,ChemkinFits}, k, j, T, P) where {N} =
  fitValue(f.form, f.diffusion, P, k, j)

# The mole fractions of the mass fractions Y, each at least 1e-20 as Cantera
# holds them in its mixture rules, and the mean molar mass, of the fractions
# as they are.
@inline function moleFractions(f::TransportFits{N}, Y) where {N}
  F = eltype(f.molarMass)
  s = zero(F)
  for k = 1 : N
    s += convert(F, Y[k]) / f.molarMass[k]
  end
  Wm = one(F) / s
  X  = SmallVec(k -> max(convert(F, 1e-20), convert(F, Y[k]) / f.molarMass[k] * Wm), Val(N))
  return X, Wm
end

# Wilke's mixture viscosity [Wilke1950], its interaction factor phi_kj
# as Cantera forms it for k >= j and from it for k < j,
# 'phi_kj = phi_jk (mu_k / mu_j)(W_j / W_k)', with no division in the square
# of pairs: the square roots' reciprocals once a species, the masses' factors
# in tables.
@inline function mixtureViscosity(f::TransportFits{N}, T, X) where {N}
  P  = logPowers(T)
  mu = SmallVec(k -> first(speciesViscosity(f, k, T, P)), Val(N))
  sq = SmallVec(k -> last(speciesViscosity(f, k, T, P)), Val(N))
  r  = SmallVec(k -> 1 / sq[k], Val(N))
  F  = eltype(mu)
  total = zero(F)
  for k = 1 : N
    total += X[k] * mu[k] / wilkeSum(f, sq, r, X, k)
  end
  return total
end

# Species k's sum, 'sum_j phi_kj X_j', its factors down column k of the tables.
@inline function wilkeSum(f::TransportFits{N}, sq, r, X, k) where {N}
  Q, S, R = f.wilkeQ, f.wilkeS, f.wilkeR
  s = zero(eltype(sq))
  for j = 1 : k
    a = 1 + sq[k] * r[j] * Q[j, k]
    s += a * a * S[j, k] * X[j]
  end
  for j = k + 1 : N
    a = 1 + sq[j] * r[k] * Q[j, k]
    q = sq[k] * r[j]
    s += a * a * S[j, k] * (q * q) * R[j, k] * X[j]
  end
  return s
end

# Mathur, Tondon and Saxena's mixture conductivity [Mathur1967].
@inline function mixtureConductivity(f::TransportFits{N}, T, X) where {N}
  P  = logPowers(T)
  F  = eltype(f.molarMass)
  s1 = zero(F)
  s2 = zero(F)
  for k = 1 : N
    lam = speciesConductivity(f, k, T, P)
    s1 += X[k] * lam
    s2 += X[k] / lam
  end
  return (s1 + 1 / s2) / 2
end

# Each species' mixture-averaged diffusivity in m^2/s at T and the pressure p,
# 'D_k = (1 - Y_k) / sum_{j != k} X_j / D_kj', which relates its mass flux to
# its mole fraction's gradient, from the floored mole fractions and the mean
# molar mass Wm. The numerator is the other species' share of the mass,
# 'sum_{j != k} X_j W_j / Wm', where Cantera's 'getMixDiffCoeffs' takes
# '(Wm - X_k W_k) / Wm': the two agree to round-off while every fraction is
# above the floor, and in a species nearly pure Cantera's difference cancels
# to a round-off divided by the floor, 0.3 m^2/s for pure carbon dioxide,
# where the sum holds the species at its diffusivity in a trace of the rest.
@inline function mixtureDiffusivities(f::TransportFits{N}, T, p, X, Wm) where {N}
  P = logPowers(T)
  return SmallVec(k -> speciesDiffusivity(f, T, p, X, Wm, P, k), Val(N))
end

# The sum runs over the species before k and those after it, two loops of no
# branch, and the binary diffusivities' common factor of the temperature,
# Cantera's fits' T^1.5, is taken out of it ('reducedDiffusion',
# 'diffusionScale').
@inline function speciesDiffusivity(f::TransportFits{N}, T, p, X, Wm, P, k) where {N}
  N == 1 && return binaryDiffusion(f, 1, 1, T, P) / p
  s = zero(eltype(X))
  for j = 1 : k - 1
    s += X[j] * (1 / reducedDiffusion(f, j, k, P))
  end
  for j = k + 1 : N
    s += X[j] * (1 / reducedDiffusion(f, j, k, P))
  end
  return diffusivityOf(f, T, p, X, Wm, P, k, s)
end

# Species k's diffusivity from its sum 's': the others' share of the mass in
# the same two loops' order.
@inline function diffusivityOf(f::TransportFits{N}, T, p, X, Wm, P, k, s) where {N}
  s <= 0 && return binaryDiffusion(f, k, k, T, P) / p
  m = zero(eltype(X))
  for j = 1 : k - 1
    m += X[j] * f.molarMass[j]
  end
  for j = k + 1 : N
    m += X[j] * f.molarMass[j]
  end
  return m * diffusionScale(f, T) / (p * Wm * s)
end

# The same diffusivities into row c of D from column at + 1, each pair's
# binary diffusivity evaluated once and added to both species' sums, which so
# take their terms in the order the function above takes them, bit for bit
# its answer at half its pairs.
@inline function mixtureDiffusivities!(D, c, at, f::TransportFits{N}, T, p, X, Wm) where {N}
  P = logPowers(T)
  if N == 1
    D[c, at + 1] = binaryDiffusion(f, 1, 1, T, P) / p
    return
  end
  for k = 1 : N
    D[c, at + k] = zero(eltype(D))
  end
  for k = 1 : N - 1
    sk = D[c, at + k]                 # its terms of the species before it
    Xk = X[k]
    for j = k + 1 : N
      inv = 1 / reducedDiffusion(f, j, k, P)
      sk += X[j] * inv
      D[c, at + j] += Xk * inv
    end
    D[c, at + k] = sk
  end
  for k = 1 : N
    D[c, at + k] = diffusivityOf(f, T, p, X, Wm, P, k, D[c, at + k])
  end
  return
end

@inline reducedDiffusion(f::TransportFits{N,CanteraFits}, j, k, P) where {N} =
  fitValue(f.form, f.diffusion, P, j, k)
@inline reducedDiffusion(f::TransportFits{N,ChemkinFits}, j, k, P) where {N} =
  fitValue(f.form, f.diffusion, P, j, k)
@inline diffusionScale(f::TransportFits{N,CanteraFits}, T) where {N} = T * sqrt(T)
@inline diffusionScale(f::TransportFits{N,ChemkinFits}, T) where {N} = one(T)
