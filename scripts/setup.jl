#!/usr/bin/env julia

using Pkg

root = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(root)
Pkg.instantiate()

examples = joinpath(root, "examples")
Pkg.activate(examples)
Pkg.instantiate()

println("Environments instantiated")
println("Root: ", root)
println("Examples: ", examples)
