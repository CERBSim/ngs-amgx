from ngsolve import *
import ngs_amgx

mesh = unit_square.shape.GenerateMesh(maxh=0.01, dim=2)

fes = H1(mesh, order=1, dirichlet=".*")
u,v = fes.TnT()

a = BilinearForm(grad(u)*grad(v)*dx)
f = LinearForm(1*v*dx).Assemble()

c = Preconditioner(a, type="amgx")
print("assemble")
a.Assemble()
inv = CGSolver(a.mat, pre=c)

gfu = GridFunction(fes)
print("solve")
gfu.vec.data = inv * f.vec

Draw(gfu)