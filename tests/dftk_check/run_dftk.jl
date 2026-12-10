# DFTK runs of the baseline preconditioners on the exported test cells.
using DFTK, NPZ, JSON, LinearAlgebra

DEFAULT = AdaptiveDiagtol()
TIGHT = AdaptiveDiagtol(; diagtol_max=1e-9, diagtol_first=1e-9)
FD(T) = (; smearing=Smearing.FermiDirac(), temperature=T)
MIXINGS = [
    ("kerker:0.5",              T -> KerkerMixing(; kTF=0.5),                           DEFAULT),
    ("ldos",                    T -> LdosMixing(; FD(T)...),                            DEFAULT),
    ("ldos_diel",               T -> LdosDielectricMixing(; εr=2.0, kTF=1.0, FD(T)...), DEFAULT),
    ("ldos_dftk_default",       T -> LdosMixing(),                                      DEFAULT),
    ("kerker:0.5+tight",        T -> KerkerMixing(; kTF=0.5),                           TIGHT),
    ("ldos+tight",              T -> LdosMixing(; FD(T)...),                            TIGHT),
    ("ldos_diel+tight",         T -> LdosDielectricMixing(; εr=2.0, kTF=1.0, FD(T)...), TIGHT),
]

function run_cell(path)
    d = npzread(path)
    L, shape = d["L"], Tuple(Int.(d["shape"]))
    n = round(Int, d["n_elec"]); @assert abs(d["n_elec"] - n) < 1e-8
    T = d["kT"]
    model = Model(Matrix(Diagonal(L)); n_electrons=n, disable_electrostatics_check=true, symmetries=false,
                  terms=[Kinetic(), DFTK.ExternalFromValues(d["vext"]), Hartree(), Xc([:lda_x, :lda_c_chachiyo])],
                  temperature=T, smearing=Smearing.FermiDirac())
    basis = PlaneWaveBasis(model; Ecut=d["ecut"], kgrid=[Int.(d["kmesh"])..., 1], fft_size=shape)
    ρ0 = reshape(d["rho0"], shape..., 1)
    out = Dict{String,Any}()
    for (name, mix, diagtolalg) in MIXINGS
        t = time()
        res = self_consistent_field(basis; ρ=ρ0, mixing=mix(T), damping=0.8, maxiter=100, diagtolalg,
                                    solver=DFTK.ScfAndersonDensitySolver(; m=8),
                                    is_converged=DFTK.ScfConvergenceDensity(1e-6), callback=identity)
        out[name] = Dict("iters" => res.converged ? res.n_iter : 100, "time" => time() - t,
                         "norms" => res.history_Δρ)
        println("  $name: $(out[name]["iters"])"); flush(stdout)
        name == "ldos+tight" && npzwrite(replace(path, ".npz" => "_rho_dftk.npy"), res.ρ[:, :, :, 1])
    end
    out
end

for f in ARGS
    name = replace(basename(f), ".npz" => "")
    println(name); flush(stdout)
    out = run_cell(joinpath(@__DIR__, "cells", basename(f)))
    open(io -> JSON.print(io, out, 1), joinpath(@__DIR__, "cells", "dftk_$name.json"), "w")
end
