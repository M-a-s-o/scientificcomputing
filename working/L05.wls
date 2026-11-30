#!/usr/bin/env wolframscript

(* --- Exercise 1 --- *)
Print["Exercise 1"]

(* Exact roots *)
Print["Exact roots using Mathematica's built-in function"]
zero = N[BesselJZero[1, 1]]
Print["First zero : ", zero]
zero = N[BesselJZero[1, 2]]
Print["Second zero: ", zero]
zero = N[BesselJZero[1, 3]]
Print["Third zero : ", zero]

(* Find Root solutions *)
Print["Roots using FindRoot:"]
zero = FindRoot[BesselJ[1, x] == 0, {x, 4}]
Print["First zero : ", zero]
zero = FindRoot[BesselJ[1, x] == 0, {x, 6.8}]
Print["Second zero: ", zero]
zero = FindRoot[BesselJ[1, x] == 0, {x, 9}]
Print["Third zero : ", zero]


(* --- Exercise 2 --- *)
Print["\nExercise 2"]

int = Integrate[Sin[x] * Exp[-x], x]
Print["Integral           : ", int]
der = D[int, x]
Print["Derivative         : ", der]
der = Simplify[der]
Print["Simplify derivative: ", der]


(* --- Exercise 3 --- *)
Print["\nExercise 3"]

sol = Solve[x * Log[x] - 3 * x + 10 == 6, x, Reals]
Print["Analytical solution: ", sol]
Print["Explicitly         : ", N[sol]]
sol = NSolve[x * Log[x] - 3 * x + 10 == 6, x, Reals]
Print["Numerical solution : ", sol]
Print[sol]


(* --- Exercise 4 --- *)
Print["\nExercise 4"]

sol = DSolve[{Derivative[2][y][x] - x * y[x] == 0, y[0] == 1, Derivative[1][y][0] == (-CubeRoot[3]) * (Gamma[2/3] / Gamma[1/3])},y[x],x]
Print["Analytical solution: ", sol]
plot = Plot[Evaluate[y[x] /. sol], {x, -10, 5}, PlotRange -> All]
Print["Exporting plot airy_dsolve.png..."]
Export["airy_dsolve.png", plot]
Print["Done"]

sol = NDSolve[{Derivative[2][y][x] - x * y[x] == 0, y[0] == 1, Derivative[1][y][0] == (-CubeRoot[3]) * (Gamma[2/3] / Gamma[1/3])},y,{x, -10, 5}]
(*Print["Numerical solution : ", sol]*)
plot = Plot[Evaluate[y[x] /. sol], {x, -10, 5}, PlotRange -> All]
Print["Exporting plot airy_ndsolve.png..."]
Export["airy_ndsolve.png", plot]
Print["Done"]
